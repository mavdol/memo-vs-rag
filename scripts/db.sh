#!/usr/bin/env bash
# Postgres + pgvector in a container, for the retrieval store.
#
#   scripts/db.sh up       start (creates the volume and applies sql/schema.sql)
#   DB_NAME=mgr_nqa scripts/db.sh up     same, for another database in the same container
#                                        (created if missing): one database per dataset
#   scripts/db.sh down     stop and remove the container (data is kept in the volume)
#   scripts/db.sh psql     open a psql shell (or: scripts/db.sh psql -c "select 1")
#   scripts/db.sh reset    down + delete the volume (all data lost)
#   scripts/db.sh status
#
# Works with Apple's `container` (macOS 26+) or Docker: same flags. Picks `container` if
# its service is running, else `docker`; override with CONTAINER_CLI=docker.
# Connection: postgres://mgr:mgr@localhost:5432/mgr (DATABASE_URL in .env.example).
# DB_NAME selects the database for `up` and `psql` (default mgr).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME=mgr-postgres
VOLUME=mgr-pgdata
# pgvector/pgvector:pg17 pinned by digest: PostgreSQL 17.12 + pgvector 0.8.7 (multi-arch).
IMAGE=pgvector/pgvector@sha256:b513c48566e4777cd3370451400000c78eda6a08131d68f4c31d4a76f27bd8fd
PORT="${PGPORT:-5432}"
DB="${DB_NAME:-mgr}"

if [[ -n "${CONTAINER_CLI:-}" ]]; then
  CLI="$CONTAINER_CLI"
elif command -v container >/dev/null && container system status >/dev/null 2>&1; then
  CLI=container
elif command -v docker >/dev/null; then
  CLI=docker
else
  echo "Need Apple 'container' (run: container system start) or Docker." >&2
  exit 1
fi

running() { "$CLI" ls --format json 2>/dev/null | grep -q "\"$NAME\"" || "$CLI" ls 2>/dev/null | grep -qw "$NAME"; }

psql_in() { "$CLI" exec -i "$NAME" psql -v ON_ERROR_STOP=1 -h 127.0.0.1 -U mgr -d "$DB" "$@"; }

wait_ready() {
  # Check over TCP: on first start the image runs a temporary, socket-only server while it
  # initialises, then restarts. Only the final server listens on TCP.
  for _ in $(seq 1 60); do
    if "$CLI" exec "$NAME" pg_isready -h 127.0.0.1 -U mgr -d mgr -q 2>/dev/null; then return 0; fi
    sleep 1
  done
  echo "Postgres did not become ready; see: $CLI logs $NAME" >&2
  exit 1
}

case "${1:-}" in
  up)
    if running; then
      echo "$NAME already running ($CLI)"
    else
      "$CLI" rm "$NAME" >/dev/null 2>&1 || true
      "$CLI" volume create "$VOLUME" >/dev/null 2>&1 || true
      # PGDATA in a subdirectory: a fresh volume may contain lost+found, which initdb rejects.
      "$CLI" run -d --name "$NAME" \
        -e POSTGRES_USER=mgr -e POSTGRES_PASSWORD=mgr -e POSTGRES_DB=mgr \
        -e PGDATA=/var/lib/postgresql/data/pgdata \
        -v "$VOLUME":/var/lib/postgresql/data \
        -p "127.0.0.1:$PORT:5432" \
        -m 1G \
        "$IMAGE" >/dev/null
      echo "started $NAME with $CLI on 127.0.0.1:$PORT"
    fi
    wait_ready
    if ! "$CLI" exec "$NAME" psql -h 127.0.0.1 -U mgr -d mgr -tAc \
        "SELECT 1 FROM pg_database WHERE datname = '$DB'" | grep -q 1; then
      "$CLI" exec "$NAME" createdb -h 127.0.0.1 -U mgr "$DB"
      echo "created database $DB"
    fi
    psql_in -q < "$ROOT/sql/schema.sql"
    echo "schema applied to $DB"
    ;;
  down)
    "$CLI" stop "$NAME" >/dev/null 2>&1 || true
    "$CLI" rm "$NAME" >/dev/null 2>&1 || true
    echo "stopped $NAME (volume $VOLUME kept)"
    ;;
  psql)
    shift
    if [[ -t 0 && $# -eq 0 ]]; then
      "$CLI" exec -it "$NAME" psql -h 127.0.0.1 -U mgr -d "$DB"
    else
      psql_in "$@"
    fi
    ;;
  reset)
    "$0" down
    "$CLI" volume rm "$VOLUME" >/dev/null 2>&1 || true
    echo "deleted volume $VOLUME"
    ;;
  status)
    if running; then echo "$NAME running ($CLI)"; else echo "$NAME not running ($CLI)"; fi
    ;;
  *)
    sed -n '2,15p' "$0"
    exit 1
    ;;
esac
