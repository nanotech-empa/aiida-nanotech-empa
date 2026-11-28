import pathlib

from aiida import engine, orm, plugins

from ...utils import common_utils, split_structure, string_utils
from ...utils.cp2k_results import calculation_boundary
from ...utils.fragment_partition import adsorption_fragment_charges
from . import cp2k_utils
from .electrostatics import apply_poisson

StructureData = plugins.DataFactory("core.structure")
Cp2kBaseWorkChain = plugins.WorkflowFactory("cp2k.base")
CubeHandlerCalculation = plugins.CalculationFactory("nanotech_empa.cubehandler")

DATA_DIR = pathlib.Path(__file__).parent.absolute() / "data"


def _apply_fragment_model(parameters, atoms, dft_params, auxiliary_dictionaries):
    """Apply one explicit model, then reject contradictory auxiliary overrides."""
    apply_poisson(parameters, atoms, dft_params)
    expected = calculation_boundary(parameters)
    for value in auxiliary_dictionaries.values():
        cp2k_utils.dict_merge(parameters, value.get_dict())
    actual = calculation_boundary(parameters)
    if actual != expected:
        raise ValueError(
            "Auxiliary electrostatic settings conflict with dft_params. "
            "Set periodic and poisson_solver explicitly in dft_params."
        )
    # Retain compatible extra POISSON settings, and validate the final FFT choice.
    poisson = parameters["FORCE_EVAL"]["DFT"]["POISSON"]
    effective = {
        "periodic": actual["periodic"],
        "poisson_solver": actual["poisson_solver"],
        "poisson_settings": {
            key: value
            for key, value in poisson.items()
            if key not in ("PERIODIC", "POISSON_SOLVER")
        },
    }
    apply_poisson(parameters, atoms, effective)


class Cp2kFragmentSeparationWorkChain(engine.WorkChain):
    """WorkChain to compute adsoprtion energy for a molecule on a substrate."""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("code", valid_type=orm.Code)
        spec.input("cubehandler_code", valid_type=orm.Code, required=False)
        # Specify the input structure and its fragments.
        spec.input(
            "structure", valid_type=StructureData, help="A molecule on a substrate."
        )

        spec.input_namespace(
            "fragments",
            valid_type=orm.List,
            help="Zero-based indices. Physical fragments must partition the structure. "
            "An explicit 'all' reference, if provided, must contain every atom once.",
        )

        spec.input(
            "protocol",
            valid_type=orm.Str,
            default=lambda: orm.Str("standard"),
            required=False,
            help="Protocol used by the work chain (geo_opt_protocol).",
        )

        spec.input(
            "dft_params",
            valid_type=orm.Dict,
            help="""
        multiplicities, dictionary: multiplicity of each fragment. Use 'all' to specify the multiplicity of the whole system.
        magnetization_per_site: Magnetization per site of the whole system.
            Magnetization per site of the fragments will be extracted automatically.
        charges, dictionary: Charges of each fragment. No need to specify the charge of the full system
            as it would be computed automatically.
        uks: Use unrestricted Kohn-Sham.
        """,
        )

        # Fixed atoms and magnetization per site defined for the whole system. Information for the fragments will extracted automatically.
        spec.input(
            "fixed_atoms",
            valid_type=orm.List,
            required=False,
            help="Fixed atoms of the whole system. Fixed atoms of the fragments will be extracted automatically.",
        )

        spec.input_namespace(
            "auxilary_dictionaries",
            valid_type=orm.Dict,
            help="Dictionaries to append to the CP2K input dictionary right before the job submission. "
            "It is useful to add constraints and collective variables to the input.",
        )

        spec.input_namespace(
            "options",
            valid_type=int,
            non_db=True,
            required=False,
            help="Define options for the cacluations: walltime, memory, CPUs, etc.",
        )
        cp2k_utils.add_restart_policy_inputs(spec)
        spec.inputs.validator = cls.validate_inputs

        # in case wfn for the whole system is available and matches uks/rks parameters
        spec.input("parent_calc_folder", valid_type=orm.RemoteData, required=False)

        spec.input(
            "serial_execution",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(False),
            required=False,
            help=(
                "Wait for each component stage before submitting the next. "
                "Parallel execution remains the default."
            ),
        )

        # Outline.
        spec.outline(
            cls.setup,
            engine.if_(cls.should_run_serially)(
                engine.while_(cls.has_pending_scfs)(
                    cls.run_scfs, cls.inspect_serial_stage
                ),
                engine.while_(cls.has_pending_opts)(
                    cls.run_geo_opts, cls.inspect_serial_stage
                ),
            ).else_(cls.run_scfs, cls.run_geo_opts),
            engine.if_(cls.should_run_cubehandler)(
                cls.run_cubehandler,
            ),
            cls.finalize,
        )

        # Dynamic outputs.
        spec.outputs.dynamic = True

        # Exit code.
        spec.exit_code(
            300,
            "ERROR_TERMINATION",
            message="One or more steps of the work chain failed.",
        )

    @staticmethod
    def validate_inputs(inputs, _=None):
        """Check the partition, charge balance and boundary model before submission."""
        try:
            charges = adsorption_fragment_charges(
                len(inputs["structure"].sites),
                inputs["fragments"],
                inputs["dft_params"].get("charges", {}),
            )
            parameters = cp2k_utils.load_protocol(
                "geo_opt_protocol.yml", inputs["protocol"].value
            )
            _apply_fragment_model(
                parameters,
                inputs["structure"].get_ase(),
                inputs["dft_params"].get_dict(),
                inputs.get("auxilary_dictionaries", {}),
            )
            # An auxiliary DFT/CHARGE applies to every SCF, not to a named component.
            for auxiliary in reversed(
                list(inputs.get("auxilary_dictionaries", {}).values())
            ):
                dft = auxiliary.get_dict().get("FORCE_EVAL", {}).get("DFT", {})
                if "CHARGE" in dft:
                    if any(float(dft["CHARGE"]) != q for q in charges.values()):
                        return "Auxiliary DFT/CHARGE conflicts with the fragment charges. Set dft_params.charges per fragment."
                    break
        except (TypeError, ValueError) as exc:
            return str(exc)

    def should_run_serially(self):
        return "serial_execution" in self.inputs and self.inputs.serial_execution.value

    def has_pending_scfs(self):
        return bool(self.ctx.pending_scfs)

    def has_pending_opts(self):
        return bool(self.ctx.pending_opts)

    def inspect_serial_stage(self):
        child = self.ctx[self.ctx.serial_phase][self.ctx.serial_fragment]
        if not child.is_finished_ok:
            self.report(
                f"Serial stage {self.ctx.serial_phase}.{self.ctx.serial_fragment} failed. "
                "No later stage will be submitted."
            )
            return self.exit_codes.ERROR_TERMINATION

    def should_run_cubehandler(self):
        return "cubehandler_code" in self.inputs

    def setup(self):
        """Setup the work chain."""

        self.report("Inspecting input and setting things up.")

        n_atoms = len(self.inputs.structure.sites)
        if "magnetization_per_site" in self.inputs.dft_params:
            n_mags = len(list(self.inputs.dft_params["magnetization_per_site"]))
            if n_mags not in (0, n_atoms):
                self.report(
                    "If set, magnetization_per_site needs a value for every atom."
                )
                return self.exit_codes.ERROR_TERMINATION

        self.ctx.pending_opts = [
            name for name in self.inputs.fragments if name != "all"
        ]
        self.ctx.pending_scfs = ["all", *self.ctx.pending_opts]
        self.ctx.cutoff = cp2k_utils.get_cutoff(structure=self.inputs.structure)

        self.ctx.file = {
            "basis": orm.SinglefileData(file=DATA_DIR / "BASIS_MOLOPT"),
            "pseudo": orm.SinglefileData(file=DATA_DIR / "POTENTIAL"),
            "dftd3": orm.SinglefileData(
                file=DATA_DIR / "dftd3.dat"
            ),  # TODO: make vdw optional
        }

        return engine.ExitCode(0)

    def run_scfs(self):
        """Run SCF calculation for the whole system and for fragments."""
        charges = adsorption_fragment_charges(
            len(self.inputs.structure.sites),
            self.inputs.fragments,
            self.inputs.dft_params.get("charges", {}),
        )
        # Firt run SCF for the whole system and its fragments.
        for inputs in split_structure.split_structure(
            structure=self.inputs.structure,
            fixed_atoms=self.inputs.fixed_atoms,
            magnetization_per_site=(
                self.inputs.dft_params.get("magnetization_per_site", None)
            ),
            fragments=self.inputs.fragments,
        ):
            if (
                self.should_run_serially()
                and inputs["label"] != self.ctx.pending_scfs[0]
            ):
                continue
            # Re-loading the input dictionary for the given protocol.
            input_dict = cp2k_utils.load_protocol(
                fname="geo_opt_protocol.yml",
                protocol=self.inputs.protocol.value,
            )

            self.report(
                f"""Running SCF for the fragment '{inputs["label"]}' consisting of {len(inputs["structure"].sites)} atoms, """
                f"""where {string_utils.list_to_string_range(inputs["fixed_atoms"]) or "None"} atoms are fixed."""
            )

            # Fragment's label.
            fragment = inputs["label"]

            # Generic inputs that are always the same.
            builder = Cp2kBaseWorkChain.get_builder()
            builder.cp2k.code = self.inputs.code
            cp2k_utils.set_restart_policy(self.inputs, builder)
            builder.handler_overrides = orm.Dict(
                {"restart_incomplete_calculation": {"enabled": True}}
            )
            builder.cp2k.metadata.options.parser_name = "cp2k_advanced_parser"

            # restart wfn in case of fragment 'all'
            if inputs["label"] == "all" and "parent_calc_folder" in self.inputs:
                builder.cp2k.parent_calc_folder = self.inputs.parent_calc_folder

            # If options are defined for a specific fragment, use them.
            if "options" in self.inputs and fragment in self.inputs.options:
                builder.cp2k.metadata.options = self.inputs.options[fragment]

            builder.cp2k.file = self.ctx.file
            input_dict["GLOBAL"]["RUN_TYPE"] = "ENERGY"
            input_dict["FORCE_EVAL"]["DFT"]["MGRID"]["CUTOFF"] = self.ctx.cutoff

            # Always compute charge density with STRIDE 2 2 2 for the SCF part of the work chain.
            input_dict["FORCE_EVAL"]["DFT"]["PRINT"]["E_DENSITY_CUBE"]["STRIDE"] = (
                "1 1 1"
            )

            input_dict["FORCE_EVAL"]["DFT"]["CHARGE"] = charges[fragment]

            if self.inputs.dft_params.get("uks"):
                input_dict["FORCE_EVAL"]["DFT"]["UKS"] = ".TRUE."

                # If the multiplicity is set, add it to the corresponding section of the input.
                if (
                    "multiplicities" in self.inputs.dft_params
                    and fragment in self.inputs.dft_params["multiplicities"]
                ):
                    input_dict["FORCE_EVAL"]["DFT"]["MULTIPLICITY"] = (
                        self.inputs.dft_params["multiplicities"][fragment]
                    )

                # Adding magnetisation tags to the structure and to the CP2K input dictionary.
                structure, kinds_dict = cp2k_utils.determine_kinds(
                    inputs["structure"], inputs["magnetization_per_site"]
                )
            else:
                structure, kinds_dict = cp2k_utils.determine_kinds(inputs["structure"])

            kinds_section = cp2k_utils.get_kinds_section(kinds_dict, protocol="gpw")
            cp2k_utils.dict_merge(input_dict, kinds_section)

            # Fixed atoms
            if "fixed_atoms" in self.inputs:
                input_dict["MOTION"]["CONSTRAINT"]["FIXED_ATOMS"]["LIST"] = (
                    string_utils.list_to_string_range(inputs["fixed_atoms"])
                )

            # Keep the common cell and coordinates, with PBC matching the model.
            atoms = structure.get_ase()
            _apply_fragment_model(
                input_dict,
                atoms,
                self.inputs.dft_params.get_dict(),
                self.inputs.get("auxilary_dictionaries", {}),
            )
            builder.cp2k.structure = StructureData(ase=atoms)

            if "max_wallclock_seconds" in self.inputs.options[fragment]:
                # Calculation might require up to 5 minutes to gracefully finish the calculation.
                input_dict["GLOBAL"]["WALLTIME"] = max(
                    self.inputs.options[fragment]["max_wallclock_seconds"] - 300, 300
                )

            builder.cp2k.parameters = orm.Dict(dict=input_dict)

            submitted_node = self.submit(builder)
            self.to_context(**{f"scf.{fragment}": submitted_node})
            if self.should_run_serially():
                self.ctx.serial_phase = "scf"
                self.ctx.serial_fragment = fragment
                self.ctx.pending_scfs.pop(0)
                break

    def run_geo_opts(self):
        for fragment in self.inputs.fragments:
            # We deliberately do not run optimisation for the full structure.
            if fragment == "all":
                continue
            if self.should_run_serially() and fragment != self.ctx.pending_opts[0]:
                continue

            # Generic inputs that are always the same.
            builder = Cp2kBaseWorkChain.get_builder()
            builder.cp2k.code = self.inputs.code
            cp2k_utils.set_restart_policy(self.inputs, builder)
            builder.handler_overrides = orm.Dict(
                {"restart_incomplete_calculation": {"enabled": True}}
            )
            builder.cp2k.metadata.options = self.inputs.options[fragment]
            builder.cp2k.file = self.ctx.file
            builder.cp2k.metadata.options.parser_name = "cp2k_advanced_parser"

            # Re-loading the input dictionary for the given protocol.
            previous_calc = self.ctx.scf[fragment]
            input_dict = previous_calc.inputs.cp2k.parameters.get_dict()
            input_dict["GLOBAL"]["RUN_TYPE"] = "GEO_OPT"

            # For the geometry optimisation, we reset STRIDE back to 4 4 4.
            input_dict["FORCE_EVAL"]["DFT"]["PRINT"]["E_DENSITY_CUBE"]["STRIDE"] = (
                "4 4 4"
            )

            builder.cp2k.parameters = orm.Dict(dict=input_dict)
            builder.cp2k.parent_calc_folder = previous_calc.outputs.remote_folder
            builder.cp2k.structure = previous_calc.inputs.cp2k.structure

            submitted_node = self.submit(builder)
            self.to_context(**{f"opt.{fragment}": submitted_node})
            if self.should_run_serially():
                self.ctx.serial_phase = "opt"
                self.ctx.serial_fragment = fragment
                self.ctx.pending_opts.pop(0)
                break

    def run_cubehandler(self):
        """Run cubehandler to build a charge-difference cube via linear combination."""
        self.report("Running CubeHandler (sum)")

        builder = CubeHandlerCalculation.get_builder()
        builder.code = self.inputs.cubehandler_code

        # Ensure geometry/SCF steps succeeded for each fragment we expect.
        # Prefer order: 'all' first (if present), then the rest in declared order.
        frags = ["all"] + [f for f in self.inputs.fragments if f != "all"]

        # Collect remote folders and construct file paths
        cube_paths = []  # "<label>/charge.cube" for each fragment

        fragment_dict = {}
        for fragment in frags:
            scf_node = self.ctx.scf[fragment]
            if scf_node is None or not common_utils.check_if_calc_ok(self, scf_node):
                return self.exit_codes.ERROR_TERMINATION
            cube_paths.append(f"{fragment}/aiida-ELECTRON_DENSITY-1_0.cube")
            fragment_dict[fragment] = scf_node.outputs.remote_folder

        builder.parent_folders = fragment_dict

        # Choose weights: default is 1.0 for the first (usually 'all') and -1.0 for the rest
        weights = [1.0] + [-1.0] * (len(cube_paths) - 1)
        builder.parameters = orm.Dict(
            dict={
                "steps": [
                    {
                        "command": "sum",
                        "args": [
                            str(x) for pair in zip(cube_paths, weights) for x in pair
                        ],
                        "options": {
                            "output": "ChargeDiff.cube",
                        },
                    },
                    {
                        "command": "shrink",
                        "args": ["ChargeDiff.cube"],
                        "options": {
                            "output_dir": "out_cubes",
                            "low_precision": True,
                        },
                    },
                ]
            }
        )
        builder.metadata = {
            "label": "charge-lowres",
            "options": {
                "resources": {
                    "num_machines": 1,
                    "num_mpiprocs_per_machine": 1,
                },
                "max_wallclock_seconds": 600,
            },
        }

        future = self.submit(builder)
        return engine.ToContext(cubehandler=future)

    def finalize(self):
        if (
            self.should_run_serially()
            and self.should_run_cubehandler()
            and not self.ctx.cubehandler.is_finished_ok
        ):
            self.report("The density-difference helper failed.")
            return self.exit_codes.ERROR_TERMINATION
        energies = {}
        self.report("Finalizing...")
        energies["all"] = self.ctx.scf["all"].outputs.output_parameters["energy"]

        separation_energy = energies["all"]
        unrelaxed_separation_energy = energies["all"]

        for fragment in list(self.inputs.fragments.keys()):
            # The geometry optimisation is not run for the full structure.
            if fragment == "all":
                continue

            energies[fragment] = {
                "unrelaxed": self.ctx.scf[fragment].outputs.output_parameters["energy"],
                "relaxed": self.ctx.opt[fragment].outputs.output_parameters["energy"],
            }
            separation_energy -= energies[fragment]["relaxed"]
            unrelaxed_separation_energy -= energies[fragment]["unrelaxed"]

        energies["unrelaxed_separation_energy"] = unrelaxed_separation_energy
        energies["separation_energy"] = separation_energy

        energies = orm.Dict(dict=energies).store()
        self.out("energies", energies)

        # Add the workchain pk to the input structure extras
        common_utils.add_extras(self.inputs.structure, "surfaces", self.node.uuid)
        if "cubehandler_code" in self.inputs:
            common_utils.add_extras(
                self.inputs.structure, "surfaces", self.ctx.cubehandler.uuid
            )
