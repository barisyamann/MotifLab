"""JASPAR Position Frequency Matrix (PFM) downloading, parsing, and motif sampling.

Supports the official JASPAR `.jaspar` format and JASPAR REST API metadata.
Row order in parsed PFM/PPM arrays is strictly ``[A, C, G, T]`` with shape ``(4, W)``,
where ``W`` is the natural motif length.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

BASES = ("A", "C", "G", "T")
JASPAR_API_BASE = "https://jaspar.elixir.no/api/v1/matrix"


@dataclass(frozen=True)
class JasparMotifProfile:
    """Verified JASPAR motif profile with PFM, PPM, and provenance metadata."""

    jaspar_id: str
    base_id: str
    version: str
    tf_name: str
    organism: str
    source_url: str
    pfm_url: str
    motif_length: int
    consensus: str
    pfm: np.ndarray  # shape (4, W), float64
    ppm: np.ndarray  # shape (4, W), float64
    pseudocount: float
    retrieved_at: str = ""

    def to_metadata_dict(self) -> dict[str, object]:
        """Return JSON-serializable metadata (excluding raw matrix arrays)."""
        data = asdict(self)
        data.pop("pfm", None)
        data.pop("ppm", None)
        return data


def fetch_jaspar_metadata(matrix_id: str, timeout: int = 30) -> dict[str, object]:
    """Query the official JASPAR REST API for a matrix profile's metadata.

    Args:
        matrix_id: Versioned JASPAR matrix ID (e.g., ``"MA0139.2"``).
        timeout: HTTP request timeout in seconds.

    Returns:
        Parsed JSON dictionary from the JASPAR API.
    """
    url = f"{JASPAR_API_BASE}/{matrix_id}/?format=json"
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.json()


def download_jaspar_pfm(
    matrix_id: str,
    output_dir: str | Path,
    timeout: int = 30,
    overwrite: bool = False,
) -> tuple[Path, str]:
    """Download an original JASPAR ``.jaspar`` PFM file from JASPAR REST API.

    Args:
        matrix_id: Versioned JASPAR matrix ID (e.g., ``"MA0139.2"``).
        output_dir: Directory where ``<matrix_id>.jaspar`` will be saved.
        timeout: HTTP request timeout in seconds.
        overwrite: Whether to re-download if the file already exists.

    Returns:
        Tuple of ``(local_file_path, pfm_url)``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pfm_url = f"{JASPAR_API_BASE}/{matrix_id}.jaspar"
    dest = out_dir / f"{matrix_id}.jaspar"

    if dest.exists() and not overwrite:
        return dest, pfm_url

    response = requests.get(pfm_url, timeout=timeout)
    response.raise_for_status()
    text = response.text.strip()
    if not text.startswith(">"):
        raise ValueError(
            f"Unexpected JASPAR PFM response for {matrix_id} from {pfm_url}."
        )
    dest.write_text(text + "\n", encoding="utf-8")
    return dest, pfm_url


def parse_jaspar_pfm(path: str | Path) -> tuple[str, str, np.ndarray]:
    """Parse a JASPAR-format PFM file into header fields and a ``(4, W)`` matrix.

    Mathematical & biological purpose:
        Extracts the per-position nucleotide frequency counts ``C[b, j]`` for
        ``b in {A, C, G, T}`` and motif positions ``j = 0 .. W - 1``.

    Args:
        path: Path to a ``.jaspar`` PFM file.

    Returns:
        Tuple ``(jaspar_id, tf_name, pfm)`` where ``pfm`` has shape ``(4, W)`` and
        dtype ``np.float64``.

    Raises:
        ValueError: If the file format is invalid or rows have inconsistent lengths.
    """
    file_path = Path(path)
    lines = [
        line.strip()
        for line in file_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(lines) < 5 or not lines[0].startswith(">"):
        raise ValueError(f"Malformed JASPAR file: {file_path}")

    header_parts = lines[0][1:].strip().split()
    if len(header_parts) < 2:
        raise ValueError(f"Expected '>MATRIX_ID TF_NAME' header, got: {lines[0]!r}")
    jaspar_id = header_parts[0]
    tf_name = " ".join(header_parts[1:])

    rows: dict[str, list[float]] = {}
    row_pattern = re.compile(r"^([ACGTacgt])\s*\[\s*([^\]]+)\s*\]$")
    for line in lines[1:5]:
        match = row_pattern.match(line)
        if not match:
            raise ValueError(f"Malformed PFM row in {file_path}: {line!r}")
        base = match.group(1).upper()
        values = [float(tok) for tok in match.group(2).split()]
        if not values:
            raise ValueError(f"Empty count row for base '{base}' in {file_path}.")
        rows[base] = values

    if set(rows.keys()) != set(BASES):
        raise ValueError(f"Missing A/C/G/T rows in {file_path}; found {sorted(rows)}.")

    lengths = {len(rows[b]) for b in BASES}
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent row lengths in {file_path}: {lengths}")

    pfm = np.array([rows[b] for b in BASES], dtype=np.float64)
    if np.any(pfm < 0):
        raise ValueError(f"Negative counts found in PFM file {file_path}.")
    return jaspar_id, tf_name, pfm


def pfm_to_ppm(pfm: np.ndarray, pseudocount: float = 0.5) -> np.ndarray:
    """Convert a Position Frequency Matrix (PFM) to a Position Probability Matrix (PPM).

    Mathematical purpose:
        Applies Laplace/Dirichlet pseudocount smoothing to avoid zero probabilities:
        ``PPM[b, j] = (PFM[b, j] + alpha) / sum_{b'}(PFM[b', j] + alpha)``,
        guaranteeing that every column forms a valid discrete probability distribution
        summing to 1.0 over ``{A, C, G, T}``.

    Args:
        pfm: Array of shape ``(4, W)`` with non-negative counts.
        pseudocount: Non-negative pseudocount ``alpha`` added to every entry.

    Returns:
        ``np.ndarray`` of shape ``(4, W)`` and dtype ``np.float64`` where columns sum to 1.
    """
    pfm_arr = np.asarray(pfm, dtype=np.float64)
    if pfm_arr.ndim != 2 or pfm_arr.shape[0] != 4 or pfm_arr.shape[1] < 1:
        raise ValueError(f"PFM must have shape (4, W) with W >= 1, got {pfm_arr.shape}.")
    if np.any(pfm_arr < 0):
        raise ValueError("PFM cannot contain negative counts.")
    if pseudocount < 0:
        raise ValueError(f"pseudocount must be >= 0, got {pseudocount}.")

    smoothed = pfm_arr + pseudocount
    col_sums = smoothed.sum(axis=0, keepdims=True)
    if np.any(col_sums <= 0):
        raise ValueError("PFM has a zero-sum column with pseudocount=0.")
    return smoothed / col_sums


def ppm_to_consensus(ppm: np.ndarray) -> str:
    """Generate the consensus DNA motif string from a PPM or PFM.

    Biological purpose:
        Selects the highest-probability nucleotide ``argmax_b PPM[b, j]`` at each
        motif position ``j``, summarizing the canonical binding preference.

    Args:
        ppm: Array of shape ``(4, W)`` ordered ``[A, C, G, T]``.

    Returns:
        Uppercase consensus motif string of length ``W``.
    """
    arr = np.asarray(ppm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 4 or arr.shape[1] < 1:
        raise ValueError(f"Matrix must have shape (4, W) with W >= 1, got {arr.shape}.")
    indices = np.argmax(arr, axis=0)
    return "".join(BASES[int(idx)] for idx in indices)


def compute_information_content(ppm: np.ndarray) -> np.ndarray:
    """Compute per-position Shannon information content in bits (0 to 2 bits).

    Mathematical purpose:
        ``IC(j) = 2 + sum_{b in {A,C,G,T}} P(b, j) * log2(P(b, j))``.
        Higher IC indicates stronger evolutionary conservation at position ``j``.
    """
    arr = np.asarray(ppm, dtype=np.float64)
    clipped = np.clip(arr, 1e-12, 1.0)
    entropy = -np.sum(clipped * np.log2(clipped), axis=0)
    return 2.0 - entropy


def sample_motif_from_ppm(
    ppm: np.ndarray,
    rng: np.random.Generator,
) -> str:
    """Sample a single DNA motif instance column-by-column from a PPM.

    Mathematical & biological purpose:
        Draws each nucleotide ``x_j ~ Categorical(PPM[:, j])`` independently across
        positions ``j = 0 .. W - 1``, simulating natural biological binding-site
        degeneracy observed in transcription factor binding sites.

    Args:
        ppm: Position Probability Matrix of shape ``(4, W)`` with columns summing to 1.
        rng: NumPy random ``Generator`` for reproducible sampling.

    Returns:
        Sampled DNA motif string of length ``W``.
    """
    arr = np.asarray(ppm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 4 or arr.shape[1] < 1:
        raise ValueError(f"PPM must have shape (4, W) with W >= 1, got {arr.shape}.")

    bases: list[str] = []
    for col_idx in range(arr.shape[1]):
        probs = arr[:, col_idx]
        probs = probs / probs.sum()
        base_idx = int(rng.choice(4, p=probs))
        bases.append(BASES[base_idx])
    return "".join(bases)


def load_jaspar_profile(
    pfm_path: str | Path,
    organism: str = "Homo sapiens",
    source_url: str = "",
    pfm_url: str = "",
    pseudocount: float = 0.5,
    retrieved_at: str = "",
) -> JasparMotifProfile:
    """Load a local ``.jaspar`` PFM file into a ``JasparMotifProfile``."""
    jaspar_id, tf_name, pfm = parse_jaspar_pfm(pfm_path)
    if "." in jaspar_id:
        base_id, version = jaspar_id.split(".", 1)
    else:
        base_id, version = jaspar_id, "1"

    ppm = pfm_to_ppm(pfm, pseudocount=pseudocount)
    consensus = ppm_to_consensus(ppm)
    return JasparMotifProfile(
        jaspar_id=jaspar_id,
        base_id=base_id,
        version=version,
        tf_name=tf_name,
        organism=organism,
        source_url=source_url or f"https://jaspar.elixir.no/matrix/{jaspar_id}/",
        pfm_url=pfm_url or f"{JASPAR_API_BASE}/{jaspar_id}.jaspar",
        motif_length=int(pfm.shape[1]),
        consensus=consensus,
        pfm=pfm,
        ppm=ppm,
        pseudocount=pseudocount,
        retrieved_at=retrieved_at,
    )


def fetch_and_save_jaspar_profiles(
    matrix_ids: list[str],
    output_dir: str | Path,
    pseudocount: float = 0.5,
    overwrite: bool = False,
) -> list[JasparMotifProfile]:
    """Download JASPAR PFM files and save verified provenance metadata JSON."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    profiles: list[JasparMotifProfile] = []
    metadata_records: list[dict[str, object]] = []

    for matrix_id in matrix_ids:
        api_meta = fetch_jaspar_metadata(matrix_id)
        pfm_path, pfm_url = download_jaspar_pfm(
            matrix_id=matrix_id,
            output_dir=out_dir,
            overwrite=overwrite,
        )
        species_list = api_meta.get("species") or []
        organism = (
            species_list[0].get("name", "Homo sapiens")
            if species_list and isinstance(species_list[0], dict)
            else "Homo sapiens"
        )
        source_url = f"https://jaspar.elixir.no/matrix/{matrix_id}/"
        profile = load_jaspar_profile(
            pfm_path=pfm_path,
            organism=organism,
            source_url=source_url,
            pfm_url=pfm_url,
            pseudocount=pseudocount,
            retrieved_at=retrieved_at,
        )
        profiles.append(profile)
        meta_entry = profile.to_metadata_dict()
        meta_entry["collection"] = api_meta.get("collection", "")
        meta_entry["family"] = api_meta.get("family", [])
        meta_entry["class"] = api_meta.get("class", [])
        meta_entry["uniprot_ids"] = api_meta.get("uniprot_ids", [])
        meta_entry["total_ic_bits"] = round(float(compute_information_content(profile.ppm).sum()), 4)
        meta_entry["pfm_file"] = pfm_path.name
        metadata_records.append(meta_entry)

    metadata_path = out_dir / "jaspar_profiles_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata_records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return profiles
