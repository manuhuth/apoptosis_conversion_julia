# Installs the Julia environment of the package MixedEffectDataIntegration (Julia 1.12, tested with 1.12.2).
#   julia install.jl
# Project.toml pins NoLimits (github.com/manuhuth/NoLimits.jl) and InteriorPointBFGS
# (github.com/manuhuth/InteriorPointBFGS.jl) to commits in [sources], Manifest.toml fixes all other packages
# of the General registry. Needs network access. The packages go to the Julia depot (JULIA_DEPOT_PATH).
using Pkg
VERSION >= v"1.11" || error("Julia 1.12 is required ([sources] in Project.toml needs Julia >= 1.11), found $VERSION")
VERSION.minor == 12 || @warn "The environment was tested with Julia 1.12.2, found $VERSION"
Pkg.activate(joinpath(@__DIR__, "MixedEffectDataIntegration"))
isempty(Pkg.Registry.reachable_registries()) && Pkg.Registry.add("General")
Pkg.instantiate()
Pkg.precompile()
# check that the installed git trees of the two GitHub packages are those of the pinned commits
trees = Dict("NoLimits" => "6376683b45272b634fb9e3040eeed2328f6d25a5",
             "InteriorPointBFGS" => "0db2e5bb0bf9fd3dcf95106ded7e72148119e630")
for (name, tree) in trees
    entry = only(filter(p -> p.name == name, collect(values(Pkg.dependencies()))))
    ok = entry.tree_hash == tree
    println(rpad(name, 20), "tree ", entry.tree_hash, ok ? "  (pinned version)" : "  (DIFFERS from the pinned version)")
    ok || error("$name is not the pinned version")
end
println("Installation complete. Run the scripts with  julia --project=MixedEffectDataIntegration ...")
