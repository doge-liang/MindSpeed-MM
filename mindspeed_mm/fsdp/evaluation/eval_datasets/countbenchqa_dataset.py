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

"""CountBenchQA dataset adapter for the FSDP2 evaluation backend.

Each row of the official CountBenchQA test parquet contains image bytes, a
caption, a counting question, and an integer answer. The official evaluation
prompt uses only the question and the numeric-answer instruction; the caption
is deliberately excluded because it can contain the answer itself. Image
bytes are cached as local files on first access, and inference reuses the
existing multimodal message interface of this repository.
"""

import hashlib
import os
import tempfile
from typing import Any

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class CountBenchQADataset(Dataset):
    """Load the official CountBenchQA test parquet and build Qwen3.5 messages."""

    # This is the prompt suffix used by the GitHub/VLMEvalKit reproduction.
    prompt_suffix = " Note that: answer with a number directly e.g. 3. Do not include any additional text."

    def __init__(
        self,
        dataset_path: str,
        max_samples: int | None = None,
        image_cache_dir: str | None = None,
    ):
        if not os.path.isfile(dataset_path):
            raise FileNotFoundError(f"CountBenchQA parquet does not exist: {dataset_path}")
        if max_samples is not None and max_samples < 0:
            raise ValueError(f"max_samples must be non-negative, got {max_samples}")

        data = pd.read_parquet(dataset_path).reset_index(drop=True)
        # ``text`` is the source image caption. It is excluded from the
        # official prompt, so a parquet without that column is valid.
        required = {"image", "question", "number"}
        missing = required.difference(data.columns)
        if missing:
            raise ValueError(f"CountBenchQA parquet is missing required column(s): {sorted(missing)}")
        self.data = data.iloc[:max_samples].reset_index(drop=True) if max_samples is not None else data
        # The framework passes a directory under result_output_path so image
        # caching still works when the dataset itself is mounted read-only.
        # Include the dataset identity because cache filenames are index-based.
        if image_cache_dir is None:
            image_cache_dir = os.path.join(tempfile.gettempdir(), "mindspeed_mm", "countbenchqa_images")
        dataset_stat = os.stat(dataset_path)
        dataset_identity = f"{os.path.realpath(dataset_path)}:{dataset_stat.st_size}:{dataset_stat.st_mtime_ns}"
        cache_namespace = hashlib.sha256(dataset_identity.encode("utf-8")).hexdigest()[:16]
        self.image_dir = os.path.join(image_cache_dir, cache_namespace)
        os.makedirs(self.image_dir, exist_ok=True)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.data.iloc[index]
        # Do not prepend ``text``/caption: CountBenchQA captions can contain
        # the numeric answer and would leak the label into the prompt.
        prompt = f"{str(row['question']).strip()}{self.prompt_suffix}"
        image_path = self._image_path(index, row["image"])
        return {
            "index": str(index),
            "answer": str(int(row["number"])),
            "image": image_path,
            "text": prompt,
            "messages": [
                {"type": "image", "value": image_path},
                {"type": "text", "value": prompt},
            ],
        }

    def _image_path(self, index: int, image: Any) -> str:
        """Cache image bytes using complete-decode checks and atomic replacement."""
        path = os.path.join(self.image_dir, f"{index:04d}.jpg")
        if self._is_decodable_image(path):
            return path
        payload = image.get("bytes") if isinstance(image, dict) else image
        if hasattr(image, "path") and image.path is not None:
            with open(image.path, "rb") as source:
                payload = source.read()
        if not payload:
            raise ValueError(f"CountBenchQA sample {index} has no image bytes")
        temp_path = None
        try:
            # Keep the temporary file in the destination directory so
            # os.replace is atomic on the same filesystem. Unique temp names
            # let distributed ranks write the same sample without a lock.
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self.image_dir, prefix=f".{index:04d}.", suffix=".tmp", delete=False
            ) as target:
                temp_path = target.name
                target.write(bytes(payload))
            if not self._is_decodable_image(temp_path):
                raise ValueError(f"CountBenchQA sample {index} contains an invalid or truncated image")
            os.replace(temp_path, path)
            temp_path = None
        finally:
            if temp_path is not None and os.path.exists(temp_path):
                os.unlink(temp_path)
        return path

    @staticmethod
    def _is_decodable_image(path: str) -> bool:
        """Check the full image payload; reading dimensions alone misses truncation."""
        if not os.path.isfile(path):
            return False
        try:
            with Image.open(path) as opened:
                opened.load()
            return True
        except (OSError, SyntaxError, ValueError):
            return False
