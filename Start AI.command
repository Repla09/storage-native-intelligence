#!/bin/sh
cd -- "$(dirname -- "$0")" || exit 1
if [ -x /opt/homebrew/bin/python3 ]; then
    exec /opt/homebrew/bin/python3 -m storage_ai serve
fi
exec python3 -m storage_ai serve
