from argparse import ArgumentParser
from pathlib import Path
import re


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


def add_prefix_to_id(name: str, digits: int, prefix: str) -> str:
    pattern = re.compile(rf"^(\d{{{digits}}})(?=$|[_.])")
    if pattern.match(name) is None:
        return name
    return prefix + name


def rename_files(directory: Path, digits: int, prefix: str, apply: bool) -> tuple[int, int]:
    renamed = 0
    collisions = 0

    for source in sorted(directory.iterdir()):
        if not source.is_file():
            continue

        new_name = add_prefix_to_id(source.name, digits, prefix)
        if new_name == source.name:
            continue

        target = source.with_name(new_name)
        if target.exists():
            collisions += 1
            print(f"[skip target exists] {source.relative_to(directory.parent)} -> {target.name}")
            continue

        print(f"[rename] {source.relative_to(directory.parent)} -> {target.name}")
        if apply:
            source.rename(target)
        renamed += 1

    return renamed, collisions


def update_split_file(path: Path, digits: int, prefix: str, apply: bool) -> int:
    changed = 0
    new_lines: list[str] = []

    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        body = line.rstrip("\r\n")
        eol = line[len(body):]
        stripped = body.strip()

        if stripped:
            new_stripped = add_prefix_to_id(stripped, digits, prefix)
            if new_stripped != stripped:
                changed += 1
                body = body.replace(stripped, new_stripped, 1)

        new_lines.append(body + eol)

    if changed:
        print(f"[update split] {path.name}: {changed} ids")
        if apply:
            path.write_text("".join(new_lines), encoding="utf-8")

    return changed


def main() -> None:
    parser = ArgumentParser(
        description=(
            "Add a leading prefix to VOC ids in JPEGImages, SegmentationClass, "
            "and ImageSets/Segmentation split files."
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
    parser.add_argument("--digits", type=int, default=6, help="Only rename ids with this many leading digits.")
    parser.add_argument("--prefix", default="0", help="Prefix to add before the numeric id. Default: 0.")
    parser.add_argument(
        "--no-update-splits",
        action="store_true",
        help="Do not update train/val/test txt files.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually rename files and rewrite split txt files. Without this flag, only prints a dry-run report.",
    )
    args = parser.parse_args()

    voc2012 = resolve_voc2012(Path(args.root))
    print(f"VOC2012: {voc2012}")
    print(f"Mode: {'apply' if args.apply else 'dry-run'}")
    print(f"Rule: first {args.digits} digits -> {args.prefix} + digits")

    image_renamed, image_collisions = rename_files(
        voc2012 / "JPEGImages", args.digits, args.prefix, args.apply
    )
    mask_renamed, mask_collisions = rename_files(
        voc2012 / "SegmentationClass", args.digits, args.prefix, args.apply
    )

    split_changed = 0
    if not args.no_update_splits:
        split_dir = voc2012 / "ImageSets" / "Segmentation"
        if split_dir.is_dir():
            for split_file in sorted(split_dir.glob("*.txt")):
                split_changed += update_split_file(split_file, args.digits, args.prefix, args.apply)

    print()
    print(f"image_renamed: {image_renamed}")
    print(f"mask_renamed: {mask_renamed}")
    print(f"split_ids_changed: {split_changed}")
    print(f"collisions: {image_collisions + mask_collisions}")

    if image_collisions or mask_collisions:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
