"""Hugging Face LeRobot 공개 원격조작(ALOHA) 샘플 데이터 다운로드 스크립트."""

from pathlib import Path
import requests

BASE_URL = "https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human/resolve/main"
FILES = {
    "info.json": f"{BASE_URL}/meta/info.json",
    "aloha_sample.parquet": f"{BASE_URL}/data/chunk-000/file-000.parquet",
}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    dest.write_bytes(response.content)
    print(f"Downloaded {dest.name} ({len(response.content):,} bytes)")


def main() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    for filename, url in FILES.items():
        download_file(url, data_dir / filename)


if __name__ == "__main__":
    main()
