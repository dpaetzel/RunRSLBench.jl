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
      imodelsFlake,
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
              overlays.overlays.xcsf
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
                    imodels
                    matplotlib
                    mlflow
                    optuna
                    scikit-learn
                    # setuptools is required by mlflow, it seems.
                    setuptools
                    xcsf
                  ]);

              }
            ];
          };
          devShell.${system} = default;
        }
      );
    };
}
