from argparse import ArgumentParser
from pathlib import Path


IMAGE_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def resolve_voc2012(path: Path) -> Path:
    path = path.expanduser().resolve()
    candidates = [
        path,
        path / "VOC2012",
        path / "VOCdevkit" / "VOC2012",
    ]

    for candidate in candidates:
        if (candidate / "JPEGImages").is_dir() and (candidate / "SegmentationClass").is_dir():
            return candidate

    checked = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise FileNotFoundError(
        "Could not find VOC2012 dataset directory with JPEGImages and SegmentationClass.\n"
        f"Checked:\n{checked}"
    )


def rename_case_safely(source: Path, target: Path) -> None:
    # On Windows, Path equality is case-insensitive, so compare names directly.
    if source.parent == target.parent and source.name == target.name:
        return

    if target.exists() and not source.samefile(target):
        raise FileExistsError(f"Target already exists: {target}")

    temp = source.with_name(f"{source.name}.tmp_lowercase_ext")
    if temp.exists():
        raise FileExistsError(f"Temporary path already exists: {temp}")

    source.rename(temp)
    temp.rename(target)


def main() -> None:
    parser = ArgumentParser(
        description="Rename image extensions in VOC2012/JPEGImages to lowercase."
    )
    parser.add_argument(
        "--root",
        default=".",
        help=(
            "Dataset path. Accepts repo root, data_root, VOCdevkit, or VOC2012. "
            "Default: current directory."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print what would be renamed; do not change files.",
    )
    args = parser.parse_args()

    voc2012 = resolve_voc2012(Path(args.root))
    image_dir = voc2012 / "JPEGImages"

    renamed = 0
    skipped_collision = 0

    print(f"VOC2012: {voc2012}")
    print(f"JPEGImages: {image_dir}")
    print(f"Mode: {'dry-run' if args.dry_run else 'rename'}")

    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file():
            continue

        suffix_lower = image_path.suffix.lower()
        if suffix_lower not in IMAGE_EXTS:
            continue

        if image_path.suffix == suffix_lower:
            continue

        target_path = image_path.with_suffix(suffix_lower)
        if target_path.exists() and not image_path.samefile(target_path):
            skipped_collision += 1
            print(f"[skip target exists] {image_path.name} -> {target_path.name}")
            continue

        print(f"[rename] {image_path.name} -> {target_path.name}")
        if not args.dry_run:
            rename_case_safely(image_path, target_path)
        renamed += 1

    print()
    print(f"renamed: {renamed}")
    print(f"skipped_collision: {skipped_collision}")

    if skipped_collision:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
