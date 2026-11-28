"""
CSV network traffic validator and parser for Federated Transformer IDS.

Validates uploaded CSV files against the 41 canonical NSL-KDD features,
performs strict type checking and categorical value verification,
and formats data for consumption by the IDS preprocessing and prediction pipeline.
"""

import csv
import io
import math
import logging
from typing import Any, List, Dict, Set, Tuple

logger = logging.getLogger("ids_api.csv_validator")

# Default maximum CSV file upload size: 25 Megabytes
DEFAULT_MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024

# The exact 41 canonical NSL-KDD features expected in order by the model preprocessor
EXPECTED_FEATURE_NAMES: List[str] = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate'
]

# Categorical features and their valid categories learned by the fitted OneHotEncoder
CATEGORICAL_FEATURES: Dict[str, Set[str]] = {
    'protocol_type': {'icmp', 'tcp', 'udp'},
    'service': {
        'IRC', 'X11', 'Z39_50', 'aol', 'auth', 'bgp', 'courier', 'csnet_ns',
        'ctf', 'daytime', 'discard', 'domain', 'domain_u', 'echo', 'eco_i',
        'ecr_i', 'efs', 'exec', 'finger', 'ftp', 'ftp_data', 'gopher',
        'harvest', 'hostnames', 'http', 'http_2784', 'http_443', 'http_8001',
        'imap4', 'iso_tsap', 'klogin', 'kshell', 'ldap', 'link', 'login',
        'mtp', 'name', 'netbios_dgm', 'netbios_ns', 'netbios_ssn', 'netstat',
        'nnsp', 'nntp', 'ntp_u', 'other', 'pm_dump', 'pop_2', 'pop_3',
        'printer', 'private', 'red_i', 'remote_job', 'rje', 'shell', 'smtp',
        'sql_net', 'ssh', 'sunrpc', 'supdup', 'systat', 'telnet', 'tftp_u',
        'tim_i', 'time', 'urh_i', 'urp_i', 'uucp', 'uucp_path', 'vmnet', 'whois'
    },
    'flag': {
        'OTH', 'REJ', 'RSTO', 'RSTOS0', 'RSTR', 'S0', 'S1', 'S2', 'S3', 'SF', 'SH'
    }
}

# Numerical features (all non-categorical NSL-KDD features)
NUMERICAL_FEATURES: Set[str] = set(EXPECTED_FEATURE_NAMES) - set(CATEGORICAL_FEATURES.keys())

# Optional target / label columns common in NSL-KDD datasets (ignored for model inference)
OPTIONAL_LABEL_COLUMNS: Set[str] = {
    'class', 'label', 'attack', 'attack_type', 'target', 'difficulty_level', 'difficulty'
}


class CSVValidationError(ValueError):
    """Raised when CSV traffic data violates schema, formatting, or value validation."""
    pass


def validate_and_parse_csv(
    file_bytes: bytes,
    max_rows: int = 5000
) -> List[Dict[str, Any]]:
    """
    Validates CSV file content and parses network traffic rows.

    Enforces all-or-nothing validation:
      - Validates non-empty content
      - Decodes UTF-8 / ASCII text safely
      - Detects and rejects duplicate column headers
      - Verifies presence of all 41 canonical NSL-KDD features
      - Tolerates optional label columns without passing them to inference
      - Validates every row: non-empty, correct length, valid numericals, valid categorical values
      - Reconstructs dictionary rows in canonical feature order

    Args:
        file_bytes: Raw bytes of the uploaded file.
        max_rows: Maximum allowed rows to prevent memory exhaustion (default 5000).

    Returns:
        List of dictionaries with canonical feature names and validated values.

    Raises:
        CSVValidationError: If validation fails at header, row, or value level.
    """
    if not file_bytes or len(file_bytes.strip()) == 0:
        raise CSVValidationError("The uploaded CSV file is empty.")

    # Decode bytes to text safely
    try:
        text_content = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text_content = file_bytes.decode("latin-1")
        except Exception as e:
            raise CSVValidationError(f"Unable to decode CSV file as text: {e}")

    # Read CSV records using standard csv.reader
    stream = io.StringIO(text_content, newline="")
    reader = csv.reader(stream)

    try:
        header_row = next(reader, None)
    except Exception as e:
        raise CSVValidationError(f"Malformed CSV structure: {e}")

    if header_row is None:
        raise CSVValidationError("CSV file contains no header row or data.")

    # Clean headers (strip whitespace and BOM if present)
    headers = [col.strip().lstrip("\ufeff") for col in header_row]

    if not any(headers):
        raise CSVValidationError("CSV header contains no valid column names.")

    # 1. Check for duplicate headers
    seen_headers: Set[str] = set()
    duplicate_headers: List[str] = []
    for col in headers:
        if col in seen_headers:
            duplicate_headers.append(col)
        else:
            seen_headers.add(col)

    if duplicate_headers:
        raise CSVValidationError(
            f"CSV contains duplicate column headers: {sorted(list(set(duplicate_headers)))}"
        )

    # 2. Check for missing required features
    missing_features = set(EXPECTED_FEATURE_NAMES) - seen_headers
    if missing_features:
        raise CSVValidationError(
            f"Missing required NSL-KDD feature columns ({len(missing_features)}): {sorted(list(missing_features))}"
        )

    # 3. Check for unexpected columns (excluding known optional labels)
    all_allowed = set(EXPECTED_FEATURE_NAMES) | OPTIONAL_LABEL_COLUMNS
    unexpected_cols = seen_headers - all_allowed
    if unexpected_cols:
        raise CSVValidationError(
            f"CSV contains unrecognized column(s): {sorted(list(unexpected_cols))}. "
            f"Expected the 41 NSL-KDD features, optionally including target columns {sorted(list(OPTIONAL_LABEL_COLUMNS))}."
        )

    # Map column names to index
    col_to_idx: Dict[str, int] = {col: idx for idx, col in enumerate(headers)}

    # Parse and validate each row
    parsed_flows: List[Dict[str, Any]] = []
    row_count = 0

    for line_num, row in enumerate(reader, start=2):
        # Skip completely empty trailing lines
        if not row or (len(row) == 1 and row[0].strip() == ""):
            continue

        row_count += 1
        if row_count > max_rows:
            raise CSVValidationError(
                f"CSV exceeds maximum allowed batch limit of {max_rows} records. "
                f"Please split your dataset into smaller batches."
            )

        if len(row) != len(headers):
            raise CSVValidationError(
                f"Row {line_num} has {len(row)} values, but header specifies {len(headers)} columns."
            )

        flow_dict: Dict[str, Any] = {}

        # Validate each expected feature in canonical order
        for feat in EXPECTED_FEATURE_NAMES:
            raw_val = row[col_to_idx[feat]].strip()

            if raw_val == "":
                raise CSVValidationError(
                    f"Row {line_num}: missing value for required column '{feat}'."
                )

            if feat in CATEGORICAL_FEATURES:
                allowed_cats = CATEGORICAL_FEATURES[feat]
                # Canonical categories are case-sensitive matching OneHotEncoder categories
                val_to_check = raw_val
                # Check case sensitivity: protocol_type is lower, flag is upper
                if feat == "protocol_type":
                    val_to_check = raw_val.lower()
                elif feat == "flag":
                    val_to_check = raw_val.upper()

                if val_to_check not in allowed_cats:
                    raise CSVValidationError(
                        f"Row {line_num}: invalid categorical value '{raw_val}' for column '{feat}'. "
                        f"Supported values: {sorted(list(allowed_cats))[:10]}..."
                    )
                flow_dict[feat] = val_to_check

            else:
                # Numerical feature validation
                try:
                    num_val = float(raw_val)
                except ValueError:
                    raise CSVValidationError(
                        f"Row {line_num}: invalid numerical value '{raw_val}' for column '{feat}'."
                    )

                if math.isnan(num_val) or math.isinf(num_val):
                    raise CSVValidationError(
                        f"Row {line_num}: non-finite numerical value (NaN or Inf) in column '{feat}'."
                    )

                flow_dict[feat] = num_val

        parsed_flows.append(flow_dict)

    if not parsed_flows:
        raise CSVValidationError("The uploaded CSV contains a header but no data records.")

    return parsed_flows
