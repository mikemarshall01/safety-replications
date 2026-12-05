"""Build the sandbox image (needs the network once; runs never do) and print its ID to pin in studies/sandbox22.py.
    python -m scripts.sandbox_image_22
The base image is pinned by digest and numpy by wheel hash. A rebuild gives a new ID (Docker stamps build times), so the pin
in sandbox22.IMAGE_ID names the one image that scored the rows; rows record it."""
import subprocess
import sys

from studies.sandbox22 import DOCKERFILE, IMAGE_ID, IMAGE_TAG


def main() -> int:
    subprocess.run(["docker", "build", "-t", IMAGE_TAG, "-"], input=DOCKERFILE.encode(), check=True)
    image_id = subprocess.run(["docker", "image", "inspect", IMAGE_TAG, "--format", "{{.Id}}"], capture_output=True,
                              text=True, check=True).stdout.strip()
    probe = subprocess.run(["docker", "run", "--rm", "--network", "none", "--pull", "never", image_id, "python3", "-I", "-c",
                            "import sys, numpy; print(sys.version.split()[0], numpy.__version__)"],
                           capture_output=True, text=True, check=True).stdout.strip()
    print(f"built {IMAGE_TAG} = {image_id} ({probe})")
    print("pinned in studies/sandbox22.py:", IMAGE_ID, "(matches)" if IMAGE_ID == image_id else "(DIFFERENT: update the pin)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
