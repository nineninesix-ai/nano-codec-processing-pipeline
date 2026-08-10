"""
Parquet shard writer for the targets pipeline.

The encode pipeline writes gzipped JSONL, which is fine at one set of codes per
row. This pipeline writes four (the original plus three augmented variants) and
a 192-dim embedding, and JSON stores every token as decimal text regardless of
dtype - so the shards would triple in size and the final load_dataset("json")
would have to reparse all of it. Parquet keeps int16 and float16 as themselves
and needs no parsing pass at the end.
"""

import os
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def build_target_schema(
    source_schema: pa.Schema,
    keep_columns: List[str],
    id_column: str,
    num_codebooks: int,
    variant_names: List[str],
    ecapa_dim: int,
) -> pa.Schema:
    """
    Assemble the output schema: passthrough columns, original codes, targets.

    Passthrough field types are taken from the source dataset rather than
    guessed, so a non-string speaker or an integer id survives unchanged.

    Args:
        source_schema: arrow schema of the source dataset
        keep_columns: columns copied through from the source
        id_column: name of the identifier column
        num_codebooks: codebooks per code set
        variant_names: augmentation variant names, e.g. ["a", "b", "c"]
        ecapa_dim: speaker embedding dimensionality

    Returns:
        The parquet schema written by every worker
    """
    fields = [pa.field("row_idx", pa.int32())]

    for col in [id_column] + [c for c in keep_columns if c != id_column]:
        idx = source_schema.get_field_index(col)
        if idx < 0:
            raise ValueError(f"Column '{col}' not present in the source dataset")
        fields.append(source_schema.field(idx))

    for i in range(1, num_codebooks + 1):
        fields.append(pa.field(f"nano_layer_{i}", pa.list_(pa.int16())))
    fields.append(pa.field("encoded_len", pa.int32()))

    fields.append(pa.field("ecapa", pa.list_(pa.float16(), ecapa_dim)))

    for name in variant_names:
        for i in range(1, num_codebooks + 1):
            fields.append(pa.field(f"aug_{name}_layer_{i}", pa.list_(pa.int16())))
        fields.append(pa.field(f"aug_{name}_kind", pa.string()))
        fields.append(pa.field(f"aug_{name}_param", pa.float32()))

    return pa.schema(fields)


class ParquetShardWriter:
    """Buffered parquet writer with file rotation and a background flush thread."""

    def __init__(self, rank: int, config, schema: pa.Schema, logger: Any):
        """
        Args:
            rank: worker rank, used in the file name
            config: the `targets` config section
            schema: output schema, shared by all workers
            logger: ProcessLogger for this worker
        """
        self.rank = rank
        self.cfg = config
        self.schema = schema
        self.logger = logger

        self.file_idx = 0
        self.rows_in_file = 0
        self.total_records = 0
        self.written_ids: List[str] = []

        self._buffer: List[Dict[str, Any]] = []
        self._chunk_rows = int(config.rows_per_chunk)
        self._rows_per_file = int(config.rows_per_file)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"pq-{rank}")
        self._pending: List[Future] = []

        self.writer = None
        self.current_path = None
        self._open_new_file()

    # ------------------------------------------------------------------ public
    def write_record(self, record: Dict[str, Any]) -> None:
        """Queue one row; flushes and rotates automatically."""
        self._buffer.append(record)
        self.rows_in_file += 1
        self.total_records += 1

        if len(self._buffer) >= self._chunk_rows:
            self._flush()

        if self.rows_in_file >= self._rows_per_file:
            self._close_current_file()
            self.file_idx += 1
            self.rows_in_file = 0
            self._open_new_file()
            self.logger.set_postfix_str(f"file={self.file_idx:05d}")

    def close(self) -> int:
        """Flush everything and return the number of files written."""
        self._close_current_file()
        self._pool.shutdown(wait=True)
        total_files = self.file_idx + (1 if self.rows_in_file > 0 else 0)
        self.logger.info(
            f"ParquetShardWriter closed: {self.total_records} rows in {total_files} files"
        )
        return total_files

    # ----------------------------------------------------------------- internals
    def _open_new_file(self) -> None:
        prefix = self.cfg.dataset_prefix
        filename = f"{prefix}-worker{self.rank:02d}-{self.file_idx:05d}.parquet"
        self.current_path = os.path.join(self.cfg.out_dir, filename)
        self.writer = pq.ParquetWriter(
            self.current_path, self.schema, compression=self.cfg.compression
        )
        self.logger.debug(f"Opened shard file: {filename}")

    def _flush(self) -> None:
        """Convert the row buffer to a table and hand it to the writer thread."""
        if not self._buffer:
            return
        rows, self._buffer = self._buffer, []
        table = self._to_table(rows)
        writer = self.writer
        self._drain(keep=1)
        self._pending.append(self._pool.submit(writer.write_table, table))

    def _to_table(self, rows: List[Dict[str, Any]]) -> pa.Table:
        columns = {}
        for field in self.schema:
            values = [r.get(field.name) for r in rows]
            columns[field.name] = pa.array(values, type=field.type)
        return pa.Table.from_pydict(columns, schema=self.schema)

    def _drain(self, keep: int) -> None:
        while len(self._pending) > keep:
            future = self._pending.pop(0)
            try:
                future.result()
            except Exception as e:
                self.logger.error(f"Parquet write failed: {str(e)[:60]}", exc=e)

    def _close_current_file(self) -> None:
        self._flush()
        self._drain(keep=0)
        if self.writer is not None:
            try:
                self.writer.close()
            except Exception as e:
                self.logger.warning(f"Error closing parquet writer: {e}")
            self.writer = None
        if self.current_path and os.path.exists(self.current_path):
            size_mb = os.path.getsize(self.current_path) / (1024 ** 2)
            self.logger.debug(
                f"Closed {os.path.basename(self.current_path)} "
                f"({self.rows_in_file} rows, {size_mb:.1f} MB)"
            )


def to_int16_tokens(arr: np.ndarray) -> np.ndarray:
    """
    Narrow codebook indices to int16 for storage.

    NanoCodec codebooks hold at most 2048 entries, so int16 is lossless here and
    quarters the size of the int64 the source dataset ships.
    """
    arr = np.asarray(arr)
    if arr.size and (arr.min() < np.iinfo(np.int16).min or arr.max() > np.iinfo(np.int16).max):
        raise ValueError(f"Token out of int16 range: [{arr.min()}, {arr.max()}]")
    return arr.astype(np.int16, copy=False)
