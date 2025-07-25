{
  inputs = {
    nixpkgs.url =
      # "github:dpaetzel/nixpkgs/dpaetzel/nixos-config";
      "github:dpaetzel/nixpkgs/update-clipmenu";

    overlays.url = "github:dpaetzel/overlays/master";

    systems.url = "github:nix-systems/default";

    devenv.url = "github:cachix/devenv";
    devenv.inputs.nixpkgs.follows = "nixpkgs";

    imodelsFlake = {
      url = "github:dpaetzel/imodels/flake";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    suprbSrc = {
      # url = "github:heidmic/suprb";
      # url = "github:dpaetzel/suprb/improve-es-early-stop";
      # url = "github:dpaetzel/suprb/add-percentiles-to-defaultlogger";
      url = "github:dpaetzel/suprb/log-elitist-genomes";
      flake = false;
    };

    xcsfSrc.url = "github:dpaetzel/xcsf/all-checkpoints";
  };

  nixConfig = {
    extra-trusted-public-keys = "devenv.cachix.org-1:w1cLUi8dv3hnoSPGAuibQv+f9TZLr6cv/Hm9XgU50cw=";
    extra-substituters = "https://devenv.cachix.org";
  };

  outputs =
    {
      self,
      nixpkgs,
      overlays,
      devenv,
      systems,
      suprbSrc,
      imodelsFlake,
      xcsfSrc,
      ...
    }@inputs:
    let
      forEachSystem = nixpkgs.lib.genAttrs (import systems);
    in
    {
      devShells = forEachSystem (
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [
              overlays.overlays.mydefaults
              imodelsFlake.overlays.imodels
              xcsfSrc.overlays.xcsf
              (final: prev: {
                pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [
                  (python-final: python-prev: {

                    suprb = python-prev.buildPythonPackage rec {
                      # enablePython = true;
                      # pythonPackages = python;
                      pyproject = true;
                      build-system = with python-prev; [
                        setuptools
                        wheel
                      ];

                      pname = "suprb";
                      version = "dev";
                      src = suprbSrc;

                      dependencies = with python-prev; [
                        numpy # ~=1.21.4
                        scipy # ~=1.7.1
                        matplotlib # ~=3.4.3
                        scikit-learn # ~=1.0.1
                        # scikit-optimize is abandoned and because of that
                        # marked as broken in nixpkgs.
                        # scikit-optimize # ~=0.9
                        pandas # ~=1.3.4
                        mlflow # ~=1.21.0
                        hypothesis # ~=6.24.2
                        joblib # ~=1.1.0
                        tqdm # ~=4.62.3
                        pytest # ~=6.2.5
                        protobuf # ~=3.20.0
                      ];
                    };
                  })
                ];
              })
            ];
          };
        in
        rec {
          default = devenv.lib.mkShell {
            inherit inputs pkgs;
            modules = [
              {
                # https://devenv.sh/reference/options/
                languages.python.enable = true;
                languages.python.package = pkgs.mypython;

                languages.julia.enable = true;
                languages.julia.package = pkgs.myjulia;

                env = {
                  # Required for Julia's PyCall. Have to Pkg.build("PyCall")
                  # whenever this is changed!
                  "PYTHON" = "${pkgs.mypython}/bin/python";
                };

                # I somehow can't specify Python dependencies via
                # `mypython.withPackages` rn.
                packages =
                  [
                    pkgs.parallel
                    # Better makefiles.
                    pkgs.just
                  ]
                  ++ (with pkgs.mypython.pkgs; [
                    suprb
                    imodels
                    matplotlib
                    mlflow
                    optuna
                    scikit-learn
                    # setuptools is required by mlflow, it seems.
                    setuptools
                    xcsf

                    # Dev stuff.
                    ipython
                  ]);

                scripts.setup= {
                  exec = ''
                    #!/usr/bin/env fish
                    # Threadsafe(r than the default). This may be run more than once in parallel
                    # by Slurm.
                    if not set -q SLURM_ARRAY_JOB_ID
                        set SLURM_ARRAY_JOB_ID noslurm
                    end
                    set fpath_lock ~/JULIALOCK-$SLURM_ARRAY_JOB_ID
                    echo "Waiting for lock $fpath_lock …"
                    while not mkdir $fpath_lock 2>/dev/null
                        sleep 1
                    end
                    echo "Acquired lock $fpath_lock."
                    and julia --project=. --eval "using Pkg; Pkg.instantiate()"
                    and julia --project=. --eval "using Pkg; Pkg.build(\"PyCall\")"
                    echo "Relinquishing lock $fpath_lock …"
                    rmdir $fpath_lock
                    echo "Relinquished lock $fpath_lock."
                  '';
                  package = pkgs.fish;
                  binary = "fish";
                };

                scripts.simulate_rand_model_maes.exec = ''
                  setup
                  julia --project=. \
                    scripts/thesis/10-dgps/simulate_rand_model_maes.jl \
                    --nworkers=$1 \
                    --ngroups=$2 \
                    $3
                '';
              }
            ];
          };
          devShell.${system} = default;
        }
      );
    };
}
