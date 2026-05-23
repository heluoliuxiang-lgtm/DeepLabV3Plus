from argparse import ArgumentParser
from pathlib import Path


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
MASK_SUFFIX = "_mask_preview"
IMAGE_SUFFIX = "_generated"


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


def find_image(image_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        image_path = image_dir / f"{stem}{ext}"
        if image_path.is_file():
            return image_path
    return None


def main() -> None:
    parser = ArgumentParser(
        description=(
            "Rename JPEGImages files from *_generated.* to *_mask_preview.* "
            "so they match SegmentationClass masks and ImageSets split ids."
        )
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
    parser.add_argument(
        "--delete-redundant-generated",
        action="store_true",
        help=(
            "If *_mask_preview.* already exists in JPEGImages, delete the matching "
            "*_generated.* file instead of leaving both names."
        ),
    )
    args = parser.parse_args()

    voc2012 = resolve_voc2012(Path(args.root))
    image_dir = voc2012 / "JPEGImages"
    mask_dir = voc2012 / "SegmentationClass"

    renamed = 0
    already_ok = 0
    missing_source = 0
    target_exists = 0

    print(f"VOC2012: {voc2012}")
    print(f"Mode: {'dry-run' if args.dry_run else 'rename'}")

    for mask_path in sorted(mask_dir.glob("*.png")):
        mask_stem = mask_path.stem
        if not mask_stem.endswith(MASK_SUFFIX):
            continue

        target_image = find_image(image_dir, mask_stem)
        if target_image is not None:
            already_ok += 1
            source_stem = mask_stem[: -len(MASK_SUFFIX)] + IMAGE_SUFFIX
            source_image = find_image(image_dir, source_stem)
            if source_image is not None and args.delete_redundant_generated:
                print(f"[delete redundant] {source_image.name}")
                if not args.dry_run:
                    source_image.unlink()
            continue

        source_stem = mask_stem[: -len(MASK_SUFFIX)] + IMAGE_SUFFIX
        source_image = find_image(image_dir, source_stem)
        if source_image is None:
            missing_source += 1
            print(f"[missing] {source_stem} -> {mask_stem}")
            continue

        target_path = image_dir / f"{mask_stem}{source_image.suffix}"
        if target_path.exists():
            target_exists += 1
            print(f"[skip target exists] {source_image.name} -> {target_path.name}")
            continue

        print(f"[rename] {source_image.name} -> {target_path.name}")
        if not args.dry_run:
            source_image.rename(target_path)
        renamed += 1

    print()
    print(f"renamed: {renamed}")
    print(f"already_ok: {already_ok}")
    print(f"missing_source: {missing_source}")
    print(f"target_exists: {target_exists}")

    if missing_source or target_exists:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
