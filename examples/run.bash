#!/bin/bash

SUPPORTED_FRAMEWORKS=("torch" "jax" "warp")
PYTHON_INTERPRETER="python3.12"
PYTHON_VENV_DIR="_envs"


function print_help() {
    echo -e "\nUsage:  $0 [-c] [-f <framework>] -e <example>"
    echo -e ""
    echo -e "  -c: Delete virtual environments before running"
    echo -e "  -e <example>: Example folder to run (e.g. gymnasium)"
    echo -e "  -f <framework>: ML framework to use [ torch, jax, warp ]"
    echo -e ""
}

function python_virtual_environment() {
    local folder="$1"
    uv venv --quiet --allow-existing --python "$PYTHON_INTERPRETER" "$PYTHON_VENV_DIR/env_$folder"
    python_executable="$PYTHON_VENV_DIR/env_$folder/bin/python"
    python_executable=$($python_executable -c "import sys; print(sys.executable)")
    echo "$python_executable"
}

function install_skrl() {
    local python_executable="$1"
    local frameworks=("${@:2}")
    echo "  |-- Installing skrl..."
    uv pip install --quiet --python "$python_executable" -e ..
    for framework in "${frameworks[@]}"; do
        echo "  |     |-- Installing ML framework ($framework)..."
        uv pip install --quiet --python "$python_executable" -e "..[$framework]"
    done
}

function run_scripts() {
    local example="$1"
    local python_executable="$2"
    local frameworks=("${@:3}")
    echo "  |-- Running '$example' scripts..."
    # Isaac Lab runs headless by default (it doesn't support the --headless argument)
    local script_args=("--headless")
    if [[ $example == "isaaclab" ]]; then
        script_args=()
    fi
    # change CWD to example folder
    cd "$example"
    # create/clean result files and runs
    echo "execution_code,duration,file" > result-stats.txt
    echo "" > result-errors.txt
    rm -rf runs/*
    # create temporary files to capture stdout/stderr
    stderr_file=$(mktemp)
    # run scripts
    for framework in "${frameworks[@]}"; do
        for file in ${framework}_*.py; do
            if [ -f "$file" ]; then
                echo "  |     |-- Running '$file'..."
                start=$(date +%s.%N)
                $python_executable $file "${script_args[@]}" > /dev/null 2>"$stderr_file"
                result=$?  # get execution code (success: 0)
                end=$(date +%s.%N)
                # log data (execution code, duration, file)
                duration=$(echo "$end - $start" | bc)
                echo "$result,$duration,$file" >> result-stats.txt
                # log errors, if any
                if [ $result -ne 0 ]; then
                    stderr=$(<"$stderr_file")
                    echo -e "\n$file" >> result-errors.txt
                    echo "$stderr" >> result-errors.txt
                fi
                # remove temporary files
                rm "$stderr_file"
            fi
        done
    done
    # change CWD back to parent folder
    cd ..
}


# parse optional arguments
examples=()
frameworks=("${SUPPORTED_FRAMEWORKS[@]}")
while getopts "cf:e:h" flag; do
    case "$flag" in
        c)
            echo "[Info] Deleting virtual environments..."
            rm -r "$PYTHON_VENV_DIR"
            mkdir -p "$PYTHON_VENV_DIR"
            ;;
        e)
            examples=($OPTARG)
            ;;
        f)
            frameworks=($OPTARG)
            ;;
        h)
            print_help
            exit 0
            ;;
    esac
done
shift $((OPTIND - 1))

# check given framework(s)
for framework in "${frameworks[@]}"; do
    if [[ ! " ${SUPPORTED_FRAMEWORKS[@]} " =~ " ${framework} " ]]; then
        echo "[Error] Framework '$framework' not supported. Supported frameworks: ${SUPPORTED_FRAMEWORKS[@]}"
        print_help
        exit 0
    fi
done

# check uv installation
if ! command -v uv > /dev/null; then
    echo "[Error] uv not found. Visit https://docs.astral.sh/uv" >&2;
    exit 1
fi

# check example folder(s)
if [ -z "$examples" ]; then
    echo "[Error] No example folder provided" >&2;
    print_help
    exit 0
fi

echo "[Info] Frameworks: ${frameworks[@]}"
echo "[Info] Examples: ${examples[@]}"

for example in "${examples[@]}"; do
    echo ""
    echo "[Info] Example: $example"
    # setup virtual environment
    echo "  |-- Creating virtual environment..."
    python_executable=$(python_virtual_environment "$example")
    echo "  |     |-- Python executable: $python_executable"
    # install per-example dependencies
    # gym
    if [[ $example == "gym" ]]; then
        install_skrl "$python_executable" "${frameworks[@]}"
        echo "  |-- Installing $example dependencies..."
        uv pip install --quiet --python "$python_executable" gym
    # gymnasium
    elif [[ $example == "gymnasium" ]]; then
        install_skrl "$python_executable" "${frameworks[@]}"
    # isaaclab
    elif [[ $example == "isaaclab" ]]; then
        echo "  |-- Installing $example dependencies..."
        # - clone Isaac Lab
        echo "  |     |-- Cloning Isaac Lab..."
        current_dir=$(pwd)
        isaaclab_dir=$PYTHON_VENV_DIR/deps/IsaacLab
        mkdir -p $isaaclab_dir
        cd $isaaclab_dir
        git init --quiet
        git remote add origin https://github.com/isaac-sim/IsaacLab.git 2>/dev/null
        git fetch --quiet
        git reset --quiet --hard origin/main
        # - install Isaac Lab (without Isaac Sim)
        echo "  |     |-- Installing Isaac Lab..."
        extras=()
        if [[ " ${frameworks[@]} " =~ " jax " ]]; then
            extras+=(--extra skrl-jax)  # CUDA-enabled JAX
        fi
        UV_PROJECT_ENVIRONMENT="$current_dir/$PYTHON_VENV_DIR/env_$example" uv sync --quiet "${extras[@]}"
        cd $current_dir
        install_skrl "$python_executable" "${frameworks[@]}"
    fi
    # run examples
    run_scripts "$example" "$python_executable" "${frameworks[@]}"
done
