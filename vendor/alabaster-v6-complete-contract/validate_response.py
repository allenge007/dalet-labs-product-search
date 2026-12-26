"""Offline structural and production semantic validation; no product or network requests."""
import json
from pathlib import Path
import sys

from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'validator'))
from services.products import catalog_native_v6

schema = json.loads((ROOT / 'scene-product-v6-response.schema.json').read_text())
validator = Draft202012Validator(schema, format_checker=FormatChecker())
if len(sys.argv) < 2:
    raise SystemExit('Usage: python validate_response.py response.json [response2.json ...]')
failed = False
for name in sys.argv[1:]:
    try:
        record = json.loads(Path(name).read_text())
        validator.validate(record)
        catalog_native_v6.validate(record)
        print(json.dumps({'file': name, 'status': 'passed'}))
    except Exception as error:
        failed = True
        print(json.dumps({'file': name, 'status': 'rejected', 'error': str(error)}))
raise SystemExit(1 if failed else 0)
