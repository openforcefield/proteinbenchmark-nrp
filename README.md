# proteinbenchmark-nrp

Scripts for running proteinbenchmarks on NRP.

## Shared NRP submission details

The different workflows in this repo share a single Kubernetes template file (`k8s_template.yaml`) that works in a consistent way. Only the run script executed within this file varies from workflow to workflow - `cyclic_peptides/cyclic_peptides_run.py` for the cyclic peptides workflow, and `umbrella-scripts/run-umbrella-window.py` for the umbrella sampling workflow. They are also submitted in a different manner for each workflow, per the `run-umbrella-windows.py` and `run-cyclic-peptides.py` submission scripts.

The jobs submitted by the two submission scripts manage pod failures and allow them to run for longer than the NRP walltime limit of 6 hours. The general outline of both job and pod is described by `k8s_template.yaml`, but this file is used as a template by the two run scripts to produce Kubernetes manifest files for each simulation.

Each pod performs the following actions:

1. Clone this repo to `/opt/repo` and check out the commit specified in `$PROTBENCH_SCRIPT_COMMIT`
2. Copy the required contents of the `/results` directory of the appropriate S3 bucket to `/results`. This step may require modification of the template file if you wish to use a different bucket.
3. Pip install the `proteinbenchmark` library from the GitHub repository
4. Execute the command `python /opt/repo/$(PROTBENCH_SCRIPT_PATH) $(PROTBENCH_SCRIPT_ARG)` in the Micromamba environment to execute an umbrella sampling window or REST2 ensemble simulation via the run script.
5. Copy any contents of the `/results` directory that are newer than the corresponding file in the S3 bucket back to the S3 bucket

If all the above succeeded, the job completes. If the run failed, step 5 is executed before the pod restarts. This is important because Kubernetes is "allowed" to stop or restart pods whenever it wants, for example to allow a higher priority job to take the pod's resources.

Note that step 2 will not fail if some required files were missing from the S3 bucket. This is because required files include outputs from previous pods that should be continued in the current pod. These outputs are not present at the start of the first pod's run, so the pod is tolerant of all files' absence. Missing files will cause errors when they are required by the script.

The template file may require some editing from time to time, for example to use a different S3 bucket or CUDA version.

The submission scripts copy the template YAML file for each submission with the following modifications:

1. The name of the job is set. It describes the user's initials, as well as the target, force field, replica and window. This ensures that all jobs have a descriptive, unique and accurate name.
2. The `$PROTBENCH_SCRIPT_COMMIT` and `$PROTBENCH_SCRIPT_PATH` environment variables are set to ensure that the current version of the run script is executed in the container (it should be committed and pushed before executing the submission script).
3. The `$PROTBENCH_REQUIRED_FILES` environment variable is set to a newline-separated list of files required by the script, which will be copied from the S3 bucket in an initialization container.
4. Other environment variables or run script arguments are set to specify the target, force field, replica, window, and any other per-simulation. configuration values. These environment variables should be consumed by the script.

### Provenance

The actual Kubernetes manifest executed by NRP is stored in the results directory. If this file already exists, the submit scripts will refuse to overwrite it to avoid deleting provenance of a previous run when the submit script has not been updated correctly. The path, repository, and commit hash of the script used in this manifest are stored in the manifest YAML file, so combined with this Git repository this should be sufficient information to reproduce a run.

### CUDA version

The CUDA version is specified in three places. I don't know if all three have to be the same or how flexible this is, but here's where they are so you can find them:

1. `k8s_template.yaml`: This defines the CUDA version installed on the node our container will run on.
2. `Dockerfile` in two places:
   1. The first line, which defines the upstream docker image to base ours on
   2. The `RUN micromamba install ...` line, which augments the Conda environment to fix the CUDA version so that installed packages are compatible.

It may be in additional places, for example the `run-cyclic-peptides.py` submission script includes it in the tag of the `DOCKER_IMAGE` constant.

To see what versions of CUDA are available on NRP at the moment, take a look at the last two columns of the output of this command:

```bash
kubectl get nodes -L nvidia.com/gpu.product,nvidia.com/cuda.runtime.major,nvidia.com/cuda.runtime.minor -l nvidia.com/gpu.product
```

### Initialization containers and root

Our Docker image is based on the [Micromamba Docker image]. This makes it very easy and fast to install packages and environments through Conda. Unfortunately, it also means that we don't have access to the root user in our main container. This is a bit of a pain because Kubernetes mounts all volumes as owned by root with 755/644 permissions (owner writes, group/other reads).

To get around this limitation, we perform a lot of initialization in other containers prior to spinning up the main container. Firstly, we clone this repository with the root-enabled `alpine/git` image in a container called `init-git`, and then we spin up `init-rclone` with the `rclone/rclone` image to download the results directory from S3 and set its permissions so that the Micromamba user can write to it. Once all the files are in place and properly permissioned, the `main` container with our custom image can take over.

There should be a way to do this [more elegantly], but I couldn't get it to work and the current strategy is... fine.

[Micromamba docker image]: https://micromamba-docker.readthedocs.io/en/latest/
[more elegantly]: https://stackoverflow.com/questions/43544370/kubernetes-how-to-set-volumemount-user-group-and-file-permissions

### Accessing results

Results are stored in an S3 bucket provided by NRP. This includes all input and output files from the pod itself. The required contents of this bucket are copied to the container's `/results` directory during initialization, and that entire directory is copied back to the bucket when a run is completed or the container stops. The `--update` switch is passed to rclone for this copy, so only files that have been changed on the pod should be copied.

To copy files from the bucket to your machine, first download the rclone config file:

```bash
kubectl get secret jm-rclone-config -o jsonpath='{.data.rclone\.conf}' | base64 --decode > ~/.config/rclone/rclone.conf
```

Then run a command like:

```bash
rclone copy --progress nrp:proteinbenchmark-jm-bucket/results results
```

Note that the name of the S3 bucket may differ.

To copy files from your machine to the bucket, only copying files that are missing from the bucket or are newer on your machine, do something like:

```bash
rclone copy --progress --update results nrp:proteinbenchmark-jm-bucket/results
```

To remove files from the bucket:

```bash
rclone delete --progress nrp:proteinbenchmark-jm-bucket/results/files/to/remove
```

Rclone *should* work with globs/wildcards, just remember to escape them so your shell doesn't process them before passing the output on to rclone. You can escape strings in most shells by prefixing with a backslash or putting the entire path in single quotes.

S3 can also be set up to provide public HTTP access to files if that's preferable!

### Useful commands and links

Visualization of GPU utilization: https://grafana.nrp-nautilus.io/d/dRG9q0Ymz/k8s-compute-resources-namespace-gpus?var-namespace=openforcefield&orgId=1&refresh=auto&from=now-1h&to=now

Visualization of CPU utilization: https://grafana.nrp-nautilus.io/d/85a562078cdf77779eaa1add43ccec1e/kubernetes-compute-resources-namespace-pods?orgId=1&refresh=10s&var-datasource=default&var-cluster=&var-namespace=openforcefield

NRP Nautilus docs: https://docs.nrp.ai/

Useful commands:

```bash
# Get the status of an underway production simulation
kubectl exec job/pb-${INITIALS}-${TARGET}-${FF}-${REPLICA}-${WINDOW} -- cat /results/${TARGET}-${FF}/replica-${REPLICA}/window-${WINDOW}/${TARGET}-${FF}-production.out

# Get a shell into a pod
kubectl exec -it ${PODNAME} -- /bin/bash

# Get a shell into a job
kubectl exec -it job/${JOBNAME} -- /bin/bash

# View the logs (with timestamps) of a pod that just restarted, including its initialization containers
kubectl logs ${PODNAME} --previous --all-containers --timestamps
```


## REST2 sampling of cyclic peptides

This workflow performs REST2 sampling on a cyclic peptide. REST2 works by splitting the system into solute and solvent and establishing a Hamiltonian replica exchange (HREX) scheme whereby the solute's forces and energies are scaled down to accelerate sampling, while the solvent is left unscaled. This accelerates solute sampling while preserving energetic overlap between rungs by leaving the majority of the atoms (i.e., the solvent) unmodified. This allows the solute to achieve temperatures of around 700 K, beyond which the enthalpic contribution to folding is expected to be zero, in only eight or so replicas with great energetic overlap. Sampling is then drawn from the lowermost rung, which uses an unmodified force field. The resulting trajectory is discontinuous but has sampling enhanced by being drawn from multiple replicas each taking their own random walk through solute temperature space.

This repository provides the following workflow:

1. Prepare `config.json`, which describes both the cyclic peptides' chemistry and the simulation conditions according to the schema or equivalent Pydantic classes `[cyclic_peptides/cyclic-smiles-from-sequence.py, cyclic_peptides/cyclic_peptides_pydantic.py, cyclic_peptides/cyclic-peptides-benchmark-v1.0.0.schema.json]`
2. Generate initial conformers of each peptide for each rung with RDKit (if RDKit cannot generate enough conformers for each rung to have its own, the generated conformers are duplicated) `[cyclic_peptides/cyclic_peptides_setup.py]`
3. Prepare solvated systems for each rung with OpenMM Modeller (first rung by box padding, other rungs to match number of molecules of each species) `[cyclic_peptides/cyclic_peptides_setup.py cont'd]`
4. Prepare HREX simulation ensembles with Gibbs sampling via OpenMMTools with the desired force field (eg, Rosemary), and scale higher rung's solute-solute and solute-solvent terms accordingly `[cyclic_peptides/cyclic_peptides_setup.py cont'd]`
5. Execute the simulations on NRP `[run-cyclic-peptides.py]`
6. Convert simulation output to aligned & reindexed DCD + PDB file pairs with canonical atom names for further analysis `[cyclic_peptides/cyclic_peptides_analyse.py]`

### Simulation configuration

Simulation configuration begins by writing `cyclic_peptides/config.json`, which defines all the information needed to prepare and execute the simulation. `config.json` must match the schema `cyclic_peptides/cyclic-peptides-benchmark-v1.0.0.schema.json`. This schema can be used by many text editors to detect errors inline while reading `config.json`, and is also implemented by `cyclic_peptides/cyclic_peptides_pydantic.py` to be read as a typed Python object. 

`config.json` lists each cyclic peptide species as a SMILES string plus metadata like a name and amino acid sequence, and then defines simulation configuration details such as box size, shape, and salt concentration, properties of the REST2 ensemble, force field, and integrator, and simulation lengths. `cyclic_peptides/cyclic-smiles-from-sequence.py` can be used to string together amino acid residue sub-SMILES into a single cyclic SMILES for the entire peptide, but `config.json` itself should be prepared by hand so that the user is familiar with the simulation configuration. With a supported text editor, each property can be moused over for a description of the property.

Note that `config.json` does not allow whole-ensemble replicates to be specified, only the number of rungs on the replica exchange ladder. Whole-ensemble replicates are specified in `run-cyclic-peptides.py` and use the same starting positions and velocities for each replicate; diversity is generated by the thermostat's random noise over the course of the production simulation.

### Simulation setup

Once `config.json` is prepared, simply run `cyclic_peptides_setup.py` from a setup directory and pass in the path to `config.json`:

```bash
mkdir cyclic_peptides/setup
cd cyclic_peptides/setup
pixi r python ../cyclic_peptides_setup.py ../config.json
```

This loads the config file, and then for each target that has not already been generated it:

1. Prepares an initial conformer for each rung (note that RDKit may duplicate these coordinates with a warning if it cannot generate sufficient conformational diversity)
2. Solvates the bottom rung with the requested box shape, padding, and NaCl molarity
3. Solvates the higher rungs with the same number of each chemical species as the lowest rung
4. Parametrizes the lowest rung as an Interchange
5. Prepares an OpenMM `System` representing the lowest rung from that Interchange with the requested HMR scheme
6. Serializes the `System` to XML and each rung to PDB
7. Prepares a `proteinbenchmark` `OpenMMHrexEnsemble` from the requested properties, solute tempering scheme, simulation lengths, and the generated boxes and initial coordinates
8. Energy minimizes and equilibrates the ensemble, then writes it to disk as OpenMMTools `.nc` files

The simulations are now ready to run.

### Simulation submission and execution

The `run-cyclic-peptides.py` script in the repository root takes care of submitting self-restarting jobs to NRP. To run a simulation, edit the constants (with names in SHOUTING_CASE) at the top of `run-cyclic-peptides.py`, then execute `pixi r python run-cyclic-peptides.py`. Please remember to set the `INITIALS` variable to your own initials so that everyone knows who to contact in case something goes wrong!

### Simulation analysis

After downloading the completed results from S3, the `<...>-storage.nc` and `<...>-checkpoint.nc` files can be converted to a more interpretable solute-only DCD + PDB file pair with `cyclic_peptides_analyse.py`:

```bash
pixi r python cyclic_peptides/cyclic_peptides_analyse.py --config-json cyclic_peptides/config.json --results cyclic_peptides/results/3.0.0a0-OPC3 --debug --overwrite-files --log-stdout | tee cyclic_peptides/cyclic_peptides_analyse_$(date +%Y%m%d%H%M).log
```

See `pixi r python cyclic_peptides/cyclic_peptides_analyse.py -h` for more details. This:

1. Selects the configurations from the lowest replica exchange rung
2. Names all atoms according to the IUPAC peptide naming rules.
3. Reindexes any positions required to satisfy (2). This may introduce further discontinuity into the trajectory when certain conformational flips occur, but since REST2 already abandons the concept of a continuous trajectory in favor of an ensemble of states this is considered acceptable.
4. Makes molecules whole and removes solvent.
5. Aligns each frame with the initial configuration in the lowest rung.
6. Writes a PDB file and DCD file with the fixed position information.

### Configuration

| To configure...                      | Look in the file...                 |
|--------------------------------------|-------------------------------------|
| Conda environment                    | Dockerfile†                         |
| Your initials (please do this)       | run-cyclic-peptides.py              |
| Number of whole-ensemble replicates  | run-cyclic-peptides.py              |
| Files required by worker pod         | run-cyclic-peptides.py              |
| Docker image                         | run-cyclic-peptides.py              |
| Path to executed setup directory     | run-cyclic-peptides.py              |
| Resources of each worker pod         | k8s_template.yaml                   |
| `proteinbenchmark` branch/commit/rev | k8s_template.yaml                   |
| S3 bucket                            | k8s_template.yaml                   |
| CUDA version                         | k8s_template.yaml and Dockerfile†   |
| Target to benchmark                  | config.json                         |
| Force field to benchmark             | config.json*                        |
| Other simulation parameters          | config.json                         |

\* Note that the component of the results directory for the force field is set in `run-cyclic-peptides.py`, and must be kept in sync with `config.json` by hand. 

† To rebuild the Docker image according to the `Dockerfile` currently checked in to the `main` branch, run this workflow: [image rebuild]

## Umbrella sampling

To run a simulation, edit the constants (with names in SHOUTING_CASE) at the top of `run-umbrella-windows.py`, then execute `run-umbrella-windows.py`. Please remember to set the `INITIALS` variable to your own initials so that everyone knows who to contact in case something goes wrong!

Each simulation window is run in its own job consisting of a single pod. See the [Shared NRP submission details](#shared-nrp-submission-details) for details on the workflow. For the umbrella sampling workflow, the NRP job runs the `umbrella-scripts/run-umbrella-window.py` script.

### Configuration

| To configure...                      | Look in the file...                  |
|--------------------------------------|--------------------------------------|
| Conda environment                    | Dockerfile (requires [image rebuild])|
| Your initials (please do this)       | run-umbrella-windows.py              |
| Number of replicas                   | run-umbrella-windows.py              |
| Number of windows                    | run-umbrella-windows.py              |
| Target to benchmark                  | run-umbrella-windows.py              |
| Force field to benchmark             | run-umbrella-windows.py              |
| Files required by worker pod         | run-umbrella-windows.py              |
| Resources of each worker pod         | k8s_template.yaml                    |
| `proteinbenchmark` branch/commit/rev | k8s_template.yaml                    |
| S3 bucket                            | k8s_template.yaml                    |

To rebuild the docker image according to the `Dockerfile` currently checked in to the `main` branch, run this workflow: [image rebuild]

[image rebuild]: https://github.com/openforcefield/proteinbenchmark-nrp/actions/workflows/rebuild-docker.yaml
