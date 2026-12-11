#!/usr/bin/env bash
# Refuse a release SBOM that is not one CycloneDX document of SPEC_VERSION naming its
# project, or that lists no components while stdin, the lockfile's runtime dependencies one
# per line, names some: an export that dropped them. A project with no runtime
# dependencies passes with none. Prints the component count.
# Usage: <runtime dependencies> | check-sbom.sh SBOM SPEC_VERSION
set -euo pipefail

sbom=${1:?usage: check-sbom.sh SBOM SPEC_VERSION}
spec=${2:?usage: check-sbom.sh SBOM SPEC_VERSION}
# Read all of stdin first, so the exporter writing it never meets a closed pipe.
dependencies=$(cat)
# Some exporters leave out an empty components array.
if ! count=$(jq -ers --arg spec "$spec" '
  if length == 1 and (.[0] |
    .bomFormat == "CycloneDX" and .specVersion == $spec and
    (.metadata.component.name | type == "string" and length > 0) and
    ((if has("components") then .components else [] end) | type == "array" and all(.[]; (.name | type == "string" and length > 0))))
  then .[0].components // [] | length
  else error("invalid CycloneDX SBOM")
  end
' "$sbom"); then
  echo "::error::$sbom is not a CycloneDX $spec SBOM"
  exit 1
fi
if [ "$count" -eq 0 ] && [ -n "$dependencies" ]; then
  echo "::error::$sbom lists no components, but the lockfile has runtime dependencies"
  exit 1
fi
echo "$sbom: $count components"
