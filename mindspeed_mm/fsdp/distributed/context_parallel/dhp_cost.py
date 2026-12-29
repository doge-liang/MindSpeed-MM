# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Profile-based DHP v1 group time estimator (equations 8–10), in milliseconds."""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite


def qwen_video_mask_factor(length: int, grid_thw: Sequence[int]) -> float:
    """Extra visible attention pairs for Qwen's full spatial video masks.

    DHP v1 leaves the conversion from a mask shape to eta unspecified. Here
    the reference counts a causal LM sequence and one causal mask per spatial
    frame. Each actual spatial frame also attends to its strict upper triangle.
    grid_thw counts patch tokens before the spatial merger.
    """
    if type(length) is not int or length < 1:
        raise ValueError("A Qwen video needs a positive language input length")
    if len(grid_thw) != 3 or any(type(dim) is not int or dim < 1 for dim in grid_thw):
        raise ValueError("A Qwen video grid must contain positive integer (t, h, w)")
    frames, height, width = grid_thw
    spatial_size = height * width
    return frames * spatial_size * (spatial_size - 1) / (
        length * (length + 1) + frames * spatial_size * (spatial_size + 1)
    )


def _nonnegative(value, field):
    if type(value) not in (float, int) or not isfinite(value) or value < 0:
        raise ValueError(f"DHP cost profile requires a finite nonnegative {field}")
    return float(value)


def _coefficients(row, key, count):
    values = row.get(key)
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError(f"DHP cost profile requires {count} coefficients for {key}")
    return tuple(_nonnegative(value, key) for value in values)


@dataclass(frozen=True)
class _DegreeCost:
    compute: tuple[float, float, float]
    communication: tuple[float, float]
    attention_compute: tuple[float, float, float]
    attention_communication: tuple[float, float]
    bandwidth_bytes_per_ms: float | None

    @classmethod
    def from_row(cls, degree, row):
        if not isinstance(row, Mapping):
            raise ValueError(f"Expected cost coefficients for CP={degree}")
        compute = _coefficients(row, "compute", 3)
        communication = _coefficients(row, "communication", 2)
        attention_compute = _coefficients(row, "attention_compute", 3)
        attention_communication = _coefficients(row, "attention_communication", 2)
        bandwidth = row.get("bandwidth_bytes_per_ms")
        if degree == 1 and (any(communication) or any(attention_communication)):
            raise ValueError("CP=1 has no Ring traffic; its communication coefficients must be zero")
        if bandwidth is not None or degree > 1:
            bandwidth = _nonnegative(bandwidth, "bandwidth_bytes_per_ms")
            if bandwidth == 0:
                raise ValueError("bandwidth_bytes_per_ms must be positive")
        return cls(compute, communication, attention_compute, attention_communication, bandwidth)

    def time_ms(self, quadratic_work, token_count):
        a1, a2, b1 = self.compute
        compute = a1 * quadratic_work + a2 * token_count + b1
        if self.bandwidth_bytes_per_ms is None:
            return compute

        a3, b2 = self.communication
        communication = a3 * token_count / self.bandwidth_bytes_per_ms + b2
        att_a1, att_a2, att_b1 = self.attention_compute
        att_a3, att_b2 = self.attention_communication
        attention_compute = att_a1 * quadratic_work + att_a2 * token_count + att_b1
        attention_communication = att_a3 * token_count / self.bandwidth_bytes_per_ms + att_b2
        # Independently fitted attention subcomponents cannot overlap more than
        # their respective totals, even when extrapolating beyond the measurements.
        overlap = min(attention_compute, attention_communication, compute, communication)
        return compute + communication - overlap


class DHPTimeEstimator:
    """Use profiles fitted separately for each CP degree. No extra division by CP."""

    def __init__(self, costs: dict[int, _DegreeCost], scope: dict | None = None):
        self._costs = costs
        self._scope = {} if scope is None else scope

    @classmethod
    def from_profile(cls, profile: Mapping):
        rows = profile.get("degrees") if isinstance(profile, Mapping) else None
        if not isinstance(rows, Mapping) or not rows:
            raise ValueError("DHP cost profile must contain a nonempty degrees mapping")
        costs = {}
        for key, row in rows.items():
            if type(key) is int:
                degree = key
            elif isinstance(key, str) and key.isascii() and key.isdecimal():
                degree = int(key)
            else:
                raise ValueError(f"Invalid DHP profile CP degree: {key!r}")
            if degree < 1 or degree in costs:
                raise ValueError(f"Invalid or duplicate DHP profile CP degree: {key!r}")
            costs[degree] = _DegreeCost.from_row(degree, row)
        scope = profile.get("scope", {})
        if not isinstance(scope, Mapping):
            raise ValueError("DHP cost profile scope must be a mapping")
        for field in ("world_size", "vision_cp"):
            if field in scope and (type(scope[field]) is not int or scope[field] < 1):
                raise ValueError(f"DHP cost profile scope requires a positive integer {field}")
        if "input_modality" in scope and scope["input_modality"] not in ("text", "video", "image", "multimodal"):
            raise ValueError("DHP cost profile input_modality must be text, video, image, or multimodal")
        if "model_id" in scope and (not isinstance(scope["model_id"], str) or not scope["model_id"].strip()):
            raise ValueError("DHP cost profile model_id must be a non-empty string")
        if "vision_trainable" in scope and type(scope["vision_trainable"]) is not bool:
            raise ValueError("DHP cost profile vision_trainable must be boolean")

        # Compare with every smaller CP size via the lowest coefficient seen so far.
        degrees = sorted(costs)
        min_degree = degrees[0]
        for degree in degrees[1:]:
            coefficient = costs[degree].compute[0]
            lowest = costs[min_degree].compute[0]
            if lowest > 0 and coefficient > lowest * 1.05:
                warnings.warn(
                    "DHP profile quadratic compute coefficient increases by more than 5% "
                    f"from CP={min_degree} ({lowest:g}) to CP={degree} ({coefficient:g}). "
                    "Long-sequence extrapolation may be inaccurate.",
                    UserWarning, stacklevel=2,
                )
                break
            if coefficient < lowest:
                min_degree = degree
        return cls(costs, dict(scope))

    def check_scope(
        self,
        world_size: int,
        vision_cp: int | None,
        vision_trainable: bool | None,
        *,
        model_id: str | None = None,
        input_modality: str | None = None,
    ):
        """Compare scope supplied with the profile to the actual microbatch."""
        modality = ("text" if vision_cp is None else "video") if input_modality is None else input_modality
        actual = {"world_size": world_size, "input_modality": modality}
        if model_id is not None:
            actual["model_id"] = model_id
        if vision_cp is not None:
            actual.update(vision_cp=vision_cp, vision_trainable=vision_trainable)
        for field, value in actual.items():
            if field in self._scope and self._scope[field] != value:
                raise ValueError(f"DHP cost profile scope {field}={self._scope[field]!r} "
                                 f"does not match training {field}={value!r}")

    @property
    def degrees(self) -> tuple[int, ...]:
        return tuple(sorted(self._costs))

    @property
    def has_ring_communication(self) -> bool:
        return any(any(cost.communication) for degree, cost in self._costs.items() if degree > 1)

    def estimate(
        self, lengths: Sequence[int], cp_size: int, mask_factors: Sequence[float] | None = None
    ) -> float:
        """Sum sequence work inside one group; charge each fitted intercept once.

        mask_factors supplies equation (8)'s extra quadratic work for the
        attention mask of each sequence. Omitting it means all masks are causal.
        """
        if type(cp_size) is not int or cp_size not in self._costs:
            raise ValueError(f"No DHP cost profile for CP={cp_size}")
        work, tokens = self._group_work(lengths, mask_factors)
        return self._costs[cp_size].time_ms(work, tokens)

    @staticmethod
    def _group_work(lengths, mask_factors):
        if not lengths or any(type(length) is not int or length <= 0 for length in lengths):
            raise ValueError("DHP group lengths must be positive integers")
        if mask_factors is None:
            quadratic_work = sum(length**2 for length in lengths)
        else:
            if len(mask_factors) != len(lengths):
                raise ValueError("Provide one mask factor per DHP group sequence")
            quadratic_work = sum(
                (1 + _nonnegative(eta, "mask factor")) * length**2
                for length, eta in zip(lengths, mask_factors)
            )
        return quadratic_work, sum(lengths)
