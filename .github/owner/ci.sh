set -euo pipefail
git ls-files -z -- '*.py' | xargs -0 -r python3 -m py_compile
git ls-files -z -- '*.js' '*.mjs' '*.cjs' | xargs -0 -r -n1 node --check
git ls-files -z -- '*.sh' | xargs -0 -r -n1 bash -n
