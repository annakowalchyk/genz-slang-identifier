"""Download the Gen-Z Slang Identifier master Google Sheet as an Excel workbook.

Run from the repository root after installing the package::

    python -m genz_slang.download_data
    python -m genz_slang.download_data --prepare

This downloads a Google Sheet that is accessible to anyone with its link.
Private Sheets require an authenticated Google API integration instead.
"""

import argparse
import logging
import os
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

import gdown
import pandas as pd

SHEET_ID = "1qF3w5H3A_3ff9xXNSIG_N3gPcUZPz_IXvJejO3OLznc"
EXPORT_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=xlsx"
DEFAULT_OUTPUT = Path("data/raw/Master_file.xlsx")
LOGGER = logging.getLogger(__name__)


def download_master_sheet(output: str | Path = DEFAULT_OUTPUT) -> Path:
    """Download the linked Google Sheet, validate XLSX content, and save it locally.

    The output is only replaced after a complete, valid workbook is received.
    This function does not upload data or credentials to GitHub.
    """
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(EXPORT_URL, headers={"User-Agent": "genz-slang-identifier/0.1"})
    temporary_path = None

    try:
        with urlopen(request, timeout=60) as response:
            # Stream to disk rather than holding a potentially large workbook in memory.
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".master-download-",
                suffix=".xlsx",
                dir=destination.parent,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                while chunk := response.read(1024 * 1024):
                    temporary_file.write(chunk)

        # When access is denied, Google often returns an HTML sign-in page.
        # XLSX is a ZIP archive with a specific internal workbook file.
        try:
            with ZipFile(temporary_path) as workbook:
                if "xl/workbook.xml" not in workbook.namelist():
                    raise ValueError("Response was not an Excel workbook")
        except BadZipFile as exc:
            raise ValueError(
                "Google did not return an Excel workbook. Check that the Sheet "
                "is shared for viewing with 'Anyone with the link', or use "
                "an authenticated Google Sheets/Drive download."
            ) from exc

        os.replace(temporary_path, destination)
        LOGGER.info("Saved Google Sheet to %s", destination)
        return destination

    except HTTPError as exc:
        raise RuntimeError(
            f"Google Sheets download failed (HTTP {exc.code}). "
            "Check the Sheet's sharing permissions and link."
        ) from exc
    except URLError as exc:
        raise RuntimeError(
            "Unable to reach Google Sheets. Check your internet connection."
        ) from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def download_dictionary() -> Path:
    """Download the baseline slang dictionary from Google Drive."""
    file_id = "1CM9yshWIr4N_qA_FuMB5Na-In0GnZI-u"
    output = Path("data/raw/slang_dictionary.csv")

    output.parent.mkdir(parents=True, exist_ok=True)

    result = gdown.download(id=file_id, output=str(output), quiet=False)

    if result is None:
        raise RuntimeError("Slang dictionary download failed.")

    LOGGER.info("Saved slang dictionary to %s", output)
    return output


def download_emoji_dictionary() -> Path:
    """Download the emoji dictionary from Google Drive."""
    file_id = "10GQsm5YWTlzeY196J0VKmH2ARbiZvOkD"
    output = Path("data/raw/emoji_dictionary.csv")

    output.parent.mkdir(parents=True, exist_ok=True)

    result = gdown.download(
        id=file_id,
        output=str(output),
        quiet=False,
    )

    if result is None:
        raise RuntimeError("Emoji dictionary download failed.")

    LOGGER.info("Saved emoji dictionary to %s", output)
    return output


def combine_dictionaries() -> Path:
    """Combine the slang and emoji dictionaries."""

    slang = pd.read_csv("data/raw/slang_dictionary.csv")
    emojis = pd.read_csv("data/raw/emoji_dictionary.csv")

    # Match the emoji columns to the slang dictionary
    emojis = emojis.rename(
        columns={
            "emoji": "keyword",
            "Description": "description",
        }
    )

    # Keep only the required columns
    emojis = emojis[["keyword", "description"]]

    # Combine dictionaries
    combined = pd.concat([slang, emojis], ignore_index=True)

    combined = combined.dropna(subset=["keyword"])
    combined = combined.drop_duplicates(subset=["keyword"])

    output = Path("data/raw/combined_dictionary.csv")
    combined.to_csv(output, index=False, encoding="utf-8")

    LOGGER.info("Slang dictionary entries: %s", len(slang))
    LOGGER.info("Emoji dictionary entries: %s", len(emojis))
    LOGGER.info("Combined dictionary entries: %s", len(combined))

    return output


def main() -> None:
    """Provide CLI options to download and optionally prepare the dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Where to save the downloaded Excel workbook",
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Run the existing data_prep.prepare_data() after downloading",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for processed outputs when --prepare is used",
    )
    parser.add_argument("--seed", type=int, default=42, help="Train/test split seed")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    path = download_master_sheet(args.output)

    download_dictionary()
    download_emoji_dictionary()
    combine_dictionaries()

    if args.prepare:
        from genz_slang.data_prep import prepare_data

        summary = prepare_data(path, args.processed_dir, seed=args.seed)
        LOGGER.info("Data preparation results: %s", summary)


if __name__ == "__main__":
    main()
