
import shutil
from pathlib import Path

import requests
from remotezip import RemoteZip


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "research" / "test_videos"

RECORD_API = "https://zenodo.org/api/records/4010759"

TARGETS = {
    "Jobs": {
        "MVI_4471.MOV": "doctor_01.MOV",
        "MVI_8875.MOV": "doctor_02.MOV",
        "MVI_5323.MOV": "doctor_03.MOV",

        "MVI_4775.MOV": "police_01.MOV",
        "MVI_5348.MOV": "police_02.MOV",
        "MVI_5346.MOV": "police_03.MOV",
    },

    "Places": {
        "MVI_3481.MOV": "hospital_01.MOV",
        "MVI_3639.MOV": "hospital_02.MOV",
        "MVI_3640.MOV": "hospital_03.MOV",
        "MVI_3483.MOV": "hospital_04.MOV",
    },

    "Society": {
        "MVI_4805.MOV": "medicine_01.MOV",
        "MVI_8934.MOV": "medicine_02.MOV",
        "MVI_4261.MOV": "medicine_03.MOV",
    }
}


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Fetching dataset metadata...")

    response = requests.get(
        RECORD_API,
        timeout=30
    )

    response.raise_for_status()

    files = response.json()["files"]

    for category, targets in TARGETS.items():

        remaining = {
            original: renamed
            for original, renamed in targets.items()
            if not (OUTPUT_DIR / renamed).exists()
        }

        archives = [
            item for item in files
            if item["key"].startswith(category + "_")
            and item["key"].lower().endswith(".zip")
        ]

        for archive in archives:

            if not remaining:
                break

            name = archive["key"]
            url = archive["links"]["self"]

            print(f"\nChecking archive: {name}")

            try:

                # Check partial download support
                with requests.get(
                    url,
                    headers={"Range": "bytes=0-0"},
                    stream=True,
                    timeout=30
                ) as probe:

                    if probe.status_code != 206:

                        print(
                            "Partial download unavailable:",
                            probe.status_code
                        )

                        continue

                with RemoteZip(url, timeout=60) as zip_file:

                    for member in zip_file.namelist():

                        filename = Path(
                            member.replace("\\", "/")
                        ).name

                        if filename not in remaining:
                            continue

                        destination = (
                            OUTPUT_DIR / remaining[filename]
                        )

                        temporary = destination.with_suffix(
                            ".part"
                        )

                        print(
                            f"Downloading {filename} "
                            f"-> {destination.name}"
                        )

                        try:

                            with zip_file.open(member) as source:

                                with temporary.open("wb") as target:

                                    shutil.copyfileobj(
                                        source,
                                        target
                                    )

                            temporary.replace(destination)

                            print(
                                "[SUCCESS]",
                                destination.name,
                                f"{destination.stat().st_size / 1024**2:.2f} MB"
                            )

                            del remaining[filename]

                        finally:

                            temporary.unlink(missing_ok=True)

            except Exception as error:

                print("[ERROR]", error)

        if remaining:

            print(
                "\nMissing videos:",
                list(remaining.keys())
            )

    print("\n--- DOWNLOAD SUMMARY ---")

    expected = [
        name
        for targets in TARGETS.values()
        for name in targets.values()
    ]

    downloaded = 0

    for name in expected:

        if (OUTPUT_DIR / name).is_file():

            print("[AVAILABLE]", name)

            downloaded += 1

        else:

            print("[MISSING]", name)

    print(f"\nAvailable: {downloaded}/{len(expected)}")

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
