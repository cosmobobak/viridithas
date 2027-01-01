{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  nativeBuildInputs = [ pkgs.rustPlatform.bindgenHook ];
  NIX_ENFORCE_NO_NATIVE = "0";
}
