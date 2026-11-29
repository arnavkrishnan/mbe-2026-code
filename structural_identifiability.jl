# Structural identifiability of the untreated dimensionless model with outputs
# p and c (Section 5.2). The initial state is treated as unknown.
#
#     julia --project=. -e 'using Pkg; Pkg.instantiate()'    # once
#     julia --project=. structural_identifiability.jl
using StructuralIdentifiability

ode = @ODEmodel(
    s'(t) = s(t) * (1 - (s(t) + i(t) + r(t))) - (b_p * p(t) + b_c * c(t)) * s(t) - phi * s(t),
    i'(t) = (b_p * p(t) + b_c * c(t)) * s(t) - (gamma + mu + phi) * i(t),
    r'(t) = gamma * i(t) - phi * r(t),
    p'(t) = i(t) - eta * (s(t) + r(t)) * p(t) - phi_p * p(t),
    c'(t) = i(t) - phi_c * c(t),
    y1(t) = p(t),
    y2(t) = c(t)
)

for (name, verdict) in assess_identifiability(ode)    # default probability 0.99
    println(rpad(string(name), 8), " => ", verdict)
end
