import time

from pathlib import Path
from urllib.request import urlretrieve


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/raw/smd"

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "NetManAIOps/OmniAnomaly/master/"
    "ServerMachineDataset"
)

MACHINES = (
    [f"machine-1-{i}" for i in range(1, 9)]
    + [f"machine-2-{i}" for i in range(1, 10)]
    + [f"machine-3-{i}" for i in range(1, 12)]
)

SPLITS = ["train", "test", "test_label"]


def download():

    downloaded = 0
    existing = 0
    failures = []

    for split in SPLITS:

        directory = DATA_DIR / split

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        for machine in MACHINES:

            filename = f"{machine}.txt"

            destination = directory / filename

            if (
                destination.exists()
                and destination.stat().st_size > 0
            ):

                existing += 1
                continue

            url = f"{BASE_URL}/{split}/{filename}"

            temporary = destination.with_suffix(
                ".part"
            )

            success = False

            for attempt in range(3):

                try:

                    urlretrieve(url, temporary)

                    temporary.replace(destination)

                    downloaded += 1

                    print(
                        f"[Downloaded] {split}/{filename}"
                    )

                    success = True

                    break

                except Exception as error:

                    print(
                        f"[Retry {attempt + 1}]",
                        filename,
                        error
                    )

                    temporary.unlink(
                        missing_ok=True
                    )

                    time.sleep(2)

            if not success:

                failures.append(
                    f"{split}/{filename}"
                )

    print("\n========== DOWNLOAD SUMMARY ==========")

    print("Machines:", len(MACHINES))
    print("Downloaded:", downloaded)
    print("Existing:", existing)
    print("Failed:", len(failures))
    print("Expected files:", len(MACHINES) * 3)

    if failures:

        print("Failed files:", failures)

        raise RuntimeError(
            "Dataset download incomplete"
        )


if __name__ == "__main__":

    download()
