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

                languages.r.enable = true;
                languages.r.package = pkgs.R;

                # This is required for RCall. Otherwise I get `ERROR: LoadError:
                # could not load symbol "Rf_allocVector"`.
                enterShell = ''
                  LD_LIBRARY_PATH="${pkgs.R}/lib/R/lib:$LD_LIBRARY_PATH"
                '';

                env = {
                  # Required for Julia's PyCall. Have to Pkg.build("PyCall")
                  # whenever this is changed!
                  "PYTHON" = "${pkgs.mypython}/bin/python";
                  # This is required for RCall. Otherwise `using RCall` is not
                  # working.
                  "R_HOME" = "${pkgs.R}/lib/R";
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
                  ]) ++ ( with pkgs.rPackages; [
                    frbs
                    XML
                  ]);

                scripts."j.".exec = ''
                  exec julia --startup-file=no --project=. "$@"
                '';

                scripts.jsetup = {
                  exec = ''
                    flock /tmp/RunRSLBench-just-setup.lock sh -c '\
                        set -e; \
                        echo "Acquired setup lock."; \
                        julia --project=. --eval "using Pkg; Pkg.instantiate(); Pkg.build(\"PyCall\"); Pkg.build(\"RCall\");" \
                        echo "Setup complete, releasing setup lock."; \
                    '
                  '';
                  package = pkgs.fish;
                  binary = "fish";
                };

                # Interestingly, I need to provide `--interactive` when I
                # provide `-L startup.jl`.
                scripts.repl.exec = ''
                  julia --startup-file=no -L startup.jl --project=. --interactive "$@"
                '';
              }
            ];
          };
          devShell.${system} = default;
        }
      );
    };
}
