"""Validation helpers for MeowDoku boards."""

from collections import Counter
from collections.abc import Sequence

Coordinate = tuple[int, int]
RegionLayout = Sequence[Sequence[int]]


def validate_region_layout(region_layout: RegionLayout) -> int:
    """Validate an N x N layout with exactly N non-empty regions; return N."""
    if not isinstance(region_layout, Sequence) or isinstance(region_layout, (str, bytes)):
        raise ValueError("Region layout must be a non-empty square sequence.")

    size = len(region_layout)
    if size == 0:
        raise ValueError("Region layout must be a non-empty square sequence.")

    if any(
        not isinstance(row, Sequence)
        or isinstance(row, (str, bytes))
        or len(row) != size
        for row in region_layout
    ):
        raise ValueError("Region layout must be an N x N square sequence.")

    labels = [label for row in region_layout for label in row]
    if any(not isinstance(label, int) or isinstance(label, bool) for label in labels):
        raise ValueError("Region identifiers must be integers.")

    counts = Counter(labels)
    if len(counts) != size:
        raise ValueError("Layout must contain exactly N regions.")

    return size


def validate_solution(region_layout: RegionLayout, cats: Sequence[Coordinate]) -> bool:
    """Return whether cats satisfy all four MeowDoku rules."""
    size = validate_region_layout(region_layout)
    if len(cats) != size:
        return False

    seen_rows: set[int] = set()
    seen_columns: set[int] = set()
    seen_regions: set[int] = set()
    coordinates: list[Coordinate] = []

    for coordinate in cats:
        if (
            not isinstance(coordinate, (tuple, list))
            or len(coordinate) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in coordinate)
        ):
            return False

        row, column = coordinate
        if not (0 <= row < size and 0 <= column < size):
            return False
        normalized = (row, column)

        region = region_layout[row][column]
        if row in seen_rows or column in seen_columns or region in seen_regions:
            return False

        seen_rows.add(row)
        seen_columns.add(column)
        seen_regions.add(region)
        coordinates.append(normalized)

    return all(
        abs(row - other_row) > 1 or abs(column - other_column) > 1
        for index, (row, column) in enumerate(coordinates)
        for other_row, other_column in coordinates[index + 1 :]
    )


def validate_fixed_cats(
    region_layout: RegionLayout, fixed_cats: Sequence[Coordinate]
) -> bool:
    """Return whether fixed cats are mutually compatible with the puzzle rules."""
    size = validate_region_layout(region_layout)
    seen_rows: set[int] = set()
    seen_columns: set[int] = set()
    seen_regions: set[int] = set()
    coordinates: list[Coordinate] = []

    for coordinate in fixed_cats:
        if (
            not isinstance(coordinate, (tuple, list))
            or len(coordinate) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in coordinate)
        ):
            return False

        row, column = coordinate
        if not (0 <= row < size and 0 <= column < size):
            return False

        region = region_layout[row][column]
        if row in seen_rows or column in seen_columns or region in seen_regions:
            return False
        if any(
            abs(row - other_row) <= 1 and abs(column - other_column) <= 1
            for other_row, other_column in coordinates
        ):
            return False

        seen_rows.add(row)
        seen_columns.add(column)
        seen_regions.add(region)
        coordinates.append((row, column))

    return True
