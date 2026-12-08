"""Download deterministico do dataset SKAB (waico/SKAB v0.9)."""

import io
import urllib.request
import zipfile
from pathlib import Path

SKAB_COMMIT = "b2c0d46c2971dcbfe71e26087b6d231998bb91c2"
SKAB_ZIP_URL = f"https://github.com/waico/SKAB/archive/{SKAB_COMMIT}.zip"


def download_skab(raw_dir: Path = Path("data/raw")) -> Path:
    """Baixa e extrai a pasta data/ do waico/SKAB para raw_dir/SKAB."""
    skab_dir = Path(raw_dir).resolve() / "SKAB"
    prefix = f"SKAB-{SKAB_COMMIT}/data/"

    print(f"Baixando SKAB ({SKAB_COMMIT[:8]})...")
    with urllib.request.urlopen(SKAB_ZIP_URL) as resp:
        with zipfile.ZipFile(io.BytesIO(resp.read())) as zf:
            for name in zf.namelist():
                if name.startswith(prefix) and not name.endswith("/"):
                    dest = skab_dir / name.removeprefix(prefix)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(name))

    csvs = list(skab_dir.rglob("*.csv"))
    assert len(csvs) == 35, f"Esperados 35 CSVs, encontrados {len(csvs)}."
    print(f"SKAB pronto em {skab_dir} ({len(csvs)} CSVs).")
    return skab_dir


if __name__ == "__main__":
    download_skab(Path(__file__).resolve().parent / "raw")
