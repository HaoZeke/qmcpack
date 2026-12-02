import pytest

from ..machines import Job, Machine


@pytest.mark.parametrize(
    "partition, cores_per_node",
    [("rome", 128), ("genoa", 192), ("gpu_a100", 72), ("gpu_h100", 64)],
)
def test_snellius_machine_topology(partition, cores_per_node):
    machine = Machine.get(f"snellius_{partition}")
    assert machine.cores_per_node == cores_per_node


def test_snellius_genoa_cpu_header():
    machine = Machine.get("snellius_genoa")
    job = Job(
        machine=machine.name,
        nodes=1,
        processes_per_node=6,
        threads=4,
        app_command="qmcpack nio.xml",
        account="example",
        constraint="scratch-node",
        minutes=15,
        outfile="run.out",
        errfile="run.err",
        user_env=False,
    )
    script = machine.write_job(job)
    assert "#SBATCH -p genoa\n" in script
    assert "#SBATCH -A example\n" in script
    assert "#SBATCH --ntasks-per-node=6\n" in script
    assert "#SBATCH --cpus-per-task=4\n" in script
    assert "#SBATCH --constraint=scratch-node\n" in script
    assert "#SBATCH --export=NONE\n" in script
    assert "--gpus" not in script
    assert "srun --cpu-bind=cores --mpi=pmix qmcpack nio.xml" in script


def test_snellius_h100_two_node_header():
    machine = Machine.get("snellius_gpu_h100")
    job = Job(
        machine=machine.name,
        nodes=2,
        processes_per_node=4,
        threads=4,
        gpus=4,
        app_command="qmcpack nio.xml",
        minutes=15,
        outfile="run.out",
        errfile="run.err",
    )
    script = machine.write_job(job)
    assert "#SBATCH -p gpu_h100\n" in script
    assert "#SBATCH -N 2\n" in script
    assert "#SBATCH --ntasks=8\n" in script
    assert "#SBATCH --ntasks-per-node=4\n" in script
    assert "#SBATCH --gpus-per-node=4\n" in script
    assert "#SBATCH --gpus=8" not in script
    assert "--gpu-bind=single:1" in script
    assert "--gpus-per-task=1" in script


def test_snellius_rejects_partial_multinode_gpu_request():
    with pytest.raises(ValueError, match="four GPUs per node"):
        Job(
            machine="snellius_gpu_h100",
            nodes=2,
            processes_per_node=1,
            gpus=1,
        )


def test_snellius_allows_partial_multinode_gpu_request_with_exclusive_nodes():
    machine = Machine.get("snellius_gpu_h100")
    job = Job(
        machine=machine.name,
        nodes=2,
        processes_per_node=1,
        gpus=1,
        sub_options="--exclusive",
        app_command="qmcpack nio.xml",
    )
    assert "#SBATCH --gpus-per-node=1\n" in machine.write_job(job)
    assert machine.sub_command(job).startswith("sbatch --exclusive ")
