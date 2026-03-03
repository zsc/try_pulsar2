#!/bin/bash
# Pulsar2 Docker wrapper script
export DOCKER_HOST=unix:///run/user/1000/docker.sock

# Check if running in terminal
if [ -t 0 ] && [ -t 1 ]; then
    TTY_FLAG="-it"
else
    TTY_FLAG=""
fi

if [ $# -eq 0 ]; then
    # Interactive mode - start bash shell
    docker run $TTY_FLAG --net host --rm -v "$PWD":/data pulsar2:5.1 /bin/bash
else
    # Command mode - run pulsar2 with arguments
    docker run $TTY_FLAG --net host --rm -v "$PWD":/data pulsar2:5.1 /opt/pulsar2/pulsar2 "$@"
fi
