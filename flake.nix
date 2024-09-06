{
  inputs = {
    nixpkgs.url = "github:dpaetzel/nixpkgs/dpaetzel/nixos-config";
    systems.url = "github:nix-systems/default";
    devenv.url = "github:cachix/devenv";

    xcsf = {
      url = "github:dpaetzel/xcsf/flake";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    imodels = {
      url = "github:dpaetzel/imodels/flake";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  nixConfig = {
    extra-trusted-public-keys =
      "devenv.cachix.org-1:w1cLUi8dv3hnoSPGAuibQv+f9TZLr6cv/Hm9XgU50cw=";
    extra-substituters = "https://devenv.cachix.org";
  };

  outputs = { self, nixpkgs, devenv, systems, xcsf, imodels, ... }@inputs:
    let forEachSystem = nixpkgs.lib.genAttrs (import systems);
    in {
      devShells = forEachSystem (system:
        let pkgs = nixpkgs.legacyPackages.${system};
            mypython = pkgs.python311;
        in rec {
          default = devenv.lib.mkShell {
            inherit inputs pkgs;
            modules = [{
              # https://devenv.sh/reference/options/
              languages.python.enable = true;
              languages.python.package = mypython;

              languages.julia.enable = true;
              env = {
                # Required for Julia's PyCall.
                "PYTHON" = "${mypython}/bin/python";
              };

              # I somehow can't specify Python dependencies via
              # `pkgs.python310.withPackages` rn.
              packages = [ pkgs.parallel ] ++ (with mypython.pkgs; [
                matplotlib
                mlflow
                optuna
                # setuptools is required by mlflow, it seems.
                setuptools
                xcsf.defaultPackage."${system}"
                imodels.packages."${system}".default
              ]);

            }];
          };
          devShell.${system} = default;
        });
    };
}
