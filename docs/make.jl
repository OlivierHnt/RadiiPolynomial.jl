using Documenter, DocumenterCodeBlocks
using RadiiPolynomial
using CairoMakie
CairoMakie.activate!(type = "png", px_per_unit = 2)

DocMeta.setdocmeta!(RadiiPolynomial, :DocTestSetup, :(using RadiiPolynomial))

const PAGES = [
    "Home" => "index.md",
    "The radii polynomial approach" => "radii_polynomial_approach.md",
    "Getting started" => [
        "getting_started/first_validation.md",
        "getting_started/lorenz_equilibria.md",
        "getting_started/cubic_root_cont.md",
        "getting_started/logistic_equation.md"
    ],
    "How to" => [
        "Overview" => "howto/index.md",
        "howto/spaces.md",
        # a pair is one entry: the sequence page is listed, the operator page is reached by the switch
        "Build sequences and matrices" => "howto/sequences.md",
        hide("howto/matrices.md"),
        "Compute a norm" => "howto/norms.md",
        hide("howto/opnorm.md"),
        "Carry an error" => "howto/infinite_sequence.md",
        hide("howto/infinite_linear_operator.md"),
        "Multiply" => "howto/product.md",
        hide("howto/multiplication.md"),
        "howto/analytic_functions.md",
        "howto/division_roots.md",
        "howto/special_operators.md",
        "howto/calculus.md",
        "howto/symmetry.md"
    ],
    "Examples" => [
        "examples/index_examples.md",
        "Steady states" => [
            "examples/steady_states/cahn_hilliard.md",
            "examples/steady_states/nonlinear_diffusion.md"
        ],
        "Periodic orbits" => [
            "examples/periodic_orbits/non_autonomous_po.md",
            "examples/periodic_orbits/lorenz_po.md"
        ],
        "Continuation" => [
            "examples/continuation/cube_root_pa.md",
            "examples/continuation/cahn_hilliard_cont.md"
        ]
    ],
    "API reference" => [
        "manual/vector_spaces.md",
        "manual/sequences.md",
        "manual/linear_operators.md",
        "manual/norms.md",
        "manual/special_operators.md"
    ]
]

makedocs(;
    modules = [RadiiPolynomial],
    authors = "Olivier Hénot",
    sitename = "RadiiPolynomial.jl",
    format = Documenter.HTML(;
        assets = ["assets/favicon.ico", "assets/radiipolynomial.css", "assets/howto_pairs.js"],
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://olivierhnt.github.io/RadiiPolynomial.jl",
        collapselevel = 1,
        mathengine = KaTeX(Dict(
            :macros => Dict(
                "\\bydef" => "\\stackrel{\\tiny\\text{def}}{=}",
                "\\num" => "\\bar{u}",
                "\\exact" => "u_\\star"
            )
        ))
    ),
    pages = PAGES,
    plugins = [CodeBlocks()],
    checkdocs = :exports,
    draft = get(ENV, "RP_DOCS_DRAFT", "false") == "true",
    warnonly = [:missing_docs]
)

deploydocs(;
    repo = "github.com/OlivierHnt/RadiiPolynomial.jl",
    devbranch = "main",
    push_preview = true
)
