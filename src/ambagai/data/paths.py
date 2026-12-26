"""Where the data stages read and write: the ``DataPaths`` object and two fixed file names.

Every path is anchored at the repository root, so ``data build`` and ``data report`` work the same
from the CLI (root is the current folder) and from the tests (root is a temporary folder).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ambagai.config.schema import ResolvedConfig

# Hash list of the partner workbooks, relative to the root; the raw check compares against it.
MANIFEST_FILE = "data/lrd-manifest.json"
# Label, split and window settings of a build, written beside labelled.parquet for the report.
LABEL_SETTINGS_FILE = "label_settings.json"


@dataclass(frozen=True)
class DataPaths:
    """Every path the data stages read or write, anchored at the repository root.

    Attributes:
        root: Repository root; every relative path in the config is read against it.
        raw: Folder that holds the partner workbooks (``data.raw_dir``).
    """

    root: Path
    raw: Path

    @classmethod
    def from_config(cls, config: ResolvedConfig, root: Path) -> DataPaths:
        """Build the paths for ``config``, resolving a relative ``data.raw_dir`` under ``root``.

        Args:
            config: Resolved run config; only ``data.raw_dir`` is read here.
            root: Repository root.

        Returns:
            The paths object for this build or report.
        """
        raw = Path(config.data.raw_dir)
        # An absolute raw_dir (a workbook folder outside the clone) is used as it is.
        return cls(root=root, raw=raw if raw.is_absolute() else root / raw)

    @property
    def interim(self) -> Path:
        """``data/interim``: outputs of ingest, clean and window."""
        return self.root / "data" / "interim"

    @property
    def processed(self) -> Path:
        """``data/processed``: labels, features, clients and the cleaning log."""
        return self.root / "data" / "processed"

    @property
    def clients(self) -> Path:
        """``data/processed/clients``: one folder per station plus the pooled sets."""
        return self.processed / "clients"

    @property
    def tables(self) -> Path:
        """``results/tables``: where ``data report`` writes T-data-1 to T-data-3."""
        return self.root / "results" / "tables"

    def groups_file(self, config: ResolvedConfig) -> Path:
        """Path of ``medicine_groups.csv`` (``data.medicine_groups_file``), relative to ``root``.

        Args:
            config: Resolved run config.

        Returns:
            The configured path, joined to ``root`` when it is relative.
        """
        path = Path(config.data.medicine_groups_file)
        return path if path.is_absolute() else self.root / path
