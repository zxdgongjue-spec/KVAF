#!/bin/bash

BASE_PORT=34555
NUM_PROCESSES=8
LOG_DIR="./logs"
PID_DIR="./pids"
nodes=(2 2 3 3 0 0 1 1)
ubdevices=(udmac1d1e2 udmac1d1e3 udmac1d1e4 udmac1d1e5 udmac0d1e2 udmac0d1e3 udmac0d1e4 udmac0d1e5)

mkdir -p $LOG_DIR $PID_DIR

start_services() {
    echo "=== Starting $NUM_PROCESSES services ==="

    for i in $(seq 0 $((NUM_PROCESSES - 1))); do
        PORT=$((BASE_PORT + i))
        PID_FILE="$PID_DIR/service_${i}.pid"
        LOG_FILE="$LOG_DIR/service_${i}.log"
        node=${nodes[i]}
        ubdevice=${ubdevices[i]}

        # 检查是否已经在运行
        if [ -f "$PID_FILE" ]; then
            OLD_PID=$(cat "$PID_FILE")
            if kill -0 $OLD_PID 2>/dev/null; then
                echo "Instance $i already running on port $PORT (PID: $OLD_PID), skipping..."
                continue
            fi
        fi

        echo "Starting instance $i on port $PORT..."

        nohup numactl --cpunodebind="$node" --membind="$node" \
            ./build-cpu/runtime/kvaf_cpu_service \
            --listen 0.0.0.0 \
            --port $PORT \
            --gather-threads 12 \
            --gather-mode active \
	        --ub-device "$ubdevice" \
            > "$LOG_FILE" 2>&1 &

        echo $! > "$PID_FILE"
        echo "  -> PID: $!, Port: $PORT, Log: $LOG_FILE"

        sleep 0.5
    done

    echo ""
    echo "=== All services started ==="
}

stop_services() {
    echo "=== Stopping all services ==="

    for i in $(seq 0 $((NUM_PROCESSES - 1))); do
        PID_FILE="$PID_DIR/service_${i}.pid"

        if [ -f "$PID_FILE" ]; then
            PID=$(cat "$PID_FILE")
            if kill -0 $PID 2>/dev/null; then
                echo "Stopping instance $i (PID: $PID)..."
                kill $PID
                rm -f "$PID_FILE"
            else
                echo "Instance $i not running, cleaning up PID file..."
                rm -f "$PID_FILE"
            fi
        else
            echo "Instance $i PID file not found"
        fi
    done

    echo "=== All services stopped ==="
}

status_services() {
    echo "=== Service Status ==="

    for i in $(seq 0 $((NUM_PROCESSES - 1))); do
        PORT=$((BASE_PORT + i))
        PID_FILE="$PID_DIR/service_${i}.pid"

        if [ -f "$PID_FILE" ]; then
            PID=$(cat "$PID_FILE")
            if kill -0 $PID 2>/dev/null; then
                echo "Instance $i: RUNNING (PID: $PID, Port: $PORT)"
            else
                echo "Instance $i: DEAD (PID file exists but process not running)"
            fi
        else
            echo "Instance $i: NOT STARTED"
        fi
    done
}

case "$1" in
    start)
        start_services
        ;;
    stop)
        stop_services
        ;;
    restart)
        stop_services
        sleep 2
        start_services
        ;;
    status)
        status_services
        ;;
    *)
        echo "Usage: $0 {start|stop|restart|status}"
        exit 1
        ;;
esac
