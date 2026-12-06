"""Collect top-level YouTube comments for the Gen-Z slang project."""

import argparse
import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

logger = logging.getLogger(__name__)


def get_youtube_client():
    """Create an authenticated YouTube API client."""
    load_dotenv()

    api_key = os.getenv("YOUTUBE_API_KEY")

    if not api_key:
        raise ValueError("YOUTUBE_API_KEY is missing from .env")

    return build(
        "youtube",
        "v3",
        developerKey=api_key,
    )


def get_comments(youtube, video_id, max_comments=50):
    """Retrieve top-level comments for one YouTube video."""
    comments = []
    next_page = None

    while len(comments) < max_comments:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=min(100, max_comments - len(comments)),
            pageToken=next_page,
            textFormat="plainText",
            order="time",
        )

        try:
            response = request.execute()
        except HttpError as error:
            logger.error(
                "Unable to retrieve comments for %s: %s",
                video_id,
                error,
            )
            break

        for item in response.get("items", []):
            comment = item["snippet"]["topLevelComment"]
            snippet = comment["snippet"]

            comments.append(
                {
                    "comment_id": comment["id"],
                    "video_id": video_id,
                    "text": snippet["textDisplay"],
                    "published_at": snippet["publishedAt"],
                }
            )

        next_page = response.get("nextPageToken")

        logger.info(
            "Collected %d comments from %s",
            len(comments),
            video_id,
        )

        if not next_page:
            break

    return comments


def collect_dataset(video_ids, max_per_video=50):
    """Collect and deduplicate comments from several videos."""
    youtube = get_youtube_client()
    all_comments = []

    for video_id in video_ids:
        logger.info("Collecting video: %s", video_id)

        comments = get_comments(
            youtube,
            video_id,
            max_comments=max_per_video,
        )

        all_comments.extend(comments)

    df = pd.DataFrame(
        all_comments,
        columns=[
            "comment_id",
            "video_id",
            "text",
            "published_at",
        ],
    )

    df = df.drop_duplicates(subset="comment_id")
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]

    return df.reset_index(drop=True)


def main():
    """Collect YouTube comments and save them locally as CSV."""
    parser = argparse.ArgumentParser(description="Collect YouTube comments for slang detection.")

    parser.add_argument(
        "--video-ids",
        nargs="+",
        required=True,
        help="One or more YouTube video IDs",
    )

    parser.add_argument(
        "--max-per-video",
        type=int,
        default=50,
        help="Maximum comments to retrieve per video",
    )

    parser.add_argument(
        "--output",
        default="data/raw/youtube_comments.csv",
        help="Output CSV location",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.max_per_video < 1:
        parser.error("--max-per-video must be positive")

    df = collect_dataset(
        args.video_ids,
        args.max_per_video,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    logger.info(
        "Saved %d comments to %s",
        len(df),
        output_path,
    )


if __name__ == "__main__":
    main()
