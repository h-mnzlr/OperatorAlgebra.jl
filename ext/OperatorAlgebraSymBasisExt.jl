module OperatorAlgebraSymBasisExt

using OperatorAlgebra

using SymBasis
using SymBasis.DigitBase
using SymBasis.Bases

using LinearAlgebra
using SparseArrays

# compatibility fix for earlier SymBasis versions that did not export `basis_states`
@static if isdefined(SymBasis.Bases, :basis_states)
    const _states = SymBasis.Bases.basis_states
else
    _states(ba) = ba.states
end

# entry k of `bi` is digit k of a basis state
_todigitsites(H, bi) = begin
    pos = OperatorAlgebra._positiondict(bi)
    todigit(s) = OperatorAlgebra.rawsite(Returns(pos[s]), s)
    mapsites(todigit, H), [todigit(s) => d for (s, d) in bi]
end

_check_basis(H, bi, ba) = begin
    for s in sites(H)
        any(p -> isequal(first(p), s), bi) || throw(ArgumentError("Site $s not found in basis"))
    end
    dims = unique([sitedims(H); sitedims(bi)])
    all(==(_base(ba)), dims) || throw(DimensionMismatch(
        "Operator and basis description have local dimensions $dims, but the basis states have base $(_base(ba))."))

    # site count of the symmetry group, else the digits in use
    ndigits_ba = isnothing(ba.sg) ? ndigits(maximum(s -> s.value, _states(ba); init=0); base=_base(ba)) : ba.sg.N
    matches = isnothing(ba.sg) ? length(bi) >= ndigits_ba : length(bi) == ndigits_ba
    matches || @warn "The basis description has $(length(bi)) sites, but the basis states have $ndigits_ba digits. " *
                     "Entry k of the description is read as digit k of a state, so an operator on part of the " *
                     "system needs the `site => dim` description of the whole system passed as `bi`."
    nothing
end

function _apply_op(o::Op, states)
    idx = OperatorAlgebra.rawsite(o.site)
    ldim = size(o.mat, 1)

    nstates = empty(states)
    for (s, ov) in states
        i = Int(read(s, idx))+1  # +1 due to conversion from bit to index
        for (j, v) in enumerate(o.mat[:, i])
            iszero(v) && continue
            new_s = write(s, idx, j-1)  # j-1 due to conversion from index to bit
            # accumulate: two input states differing only at `idx` can map onto the same
            # output state, so their contributions are summed
            nstates[new_s] = get(nstates, new_s, zero(valtype(nstates))) + v * ov
        end
    end
    nstates
end
function _apply_op(oc::OpChain, states)
    # OpChain([A, B]) is the matrix product A*B: apply the rightmost factor first.
    for o in reverse(oc.ops)
        states = _apply_op(o, states)
    end
    states
end
function _apply_op(os::OpSum, states)
    nstates = empty(states)
    for o in os.ops
        merge_states = _apply_op(o, states)
        for (s, v) in merge_states
            ov = get(nstates, s, zero(valtype(nstates)))
            nstates[s] = v + ov
        end
    end
    
    _filter_too_small(nstates)
end

function _filter_too_small(
    vals_dict::Dict{<:Any,Tv}; cutoff=1e2 * eps(real(Tv))
) where {Tv<:Union{AbstractFloat,Complex{<:AbstractFloat}}}
    isempty(vals_dict) && return vals_dict
    maxval = maximum(abs, values(vals_dict))
    filter(p -> abs(p[2]) > maxval * cutoff, vals_dict)
end
_filter_too_small(vals_dict) = vals_dict  # if we do not know the type, we won't filter

OperatorAlgebra.apply!(H::AbstractOp, v::AbstractVector, ba::SymBasis.Bases.Basis, bi::AbstractVector{<:Pair}=basis_info(H)) = begin
    _check_basis(H, bi, ba)
    vout = complex(zero(v))

    Hd, digitbi = _todigitsites(H, bi)
    flat = OperatorAlgebra._jw_expand(Hd, digitbi)

    for (n, val) in enumerate(v)
        iszero(val) && continue
        s = _states(ba)[n]
        applied_s = _apply_op(flat, Dict(s => val))
        for (s2, v2) in applied_s
            repr_s, repr_f = representative(s2, ba)
            m = state_index(ba, repr_s)
            isnothing(m) && continue

            norm_factor = sqrt(ba.norms[m]/ ba.norms[n])

            vout[m] += v2 * repr_f * norm_factor
        end
    end
    
    copy!(v, vout)
    v
end

function _symmetry_reduced_H_sparse(H, ba, bi; check_hermitian=true, tol=nothing)
    Hd, digitbi = _todigitsites(H, bi)
    flat = OperatorAlgebra._jw_expand(Hd, digitbi)
    Tel = complex(float(eltype(flat)))
    tol = isnothing(tol) ? sqrt(eps(real(Tel))) : tol

    I_vec = Int64[]
    J_vec = Int64[]
    V_vec = ComplexF64[]

    for (n, state1) in enumerate(_states(ba))
        applied_s = _apply_op(flat, Dict(state1 => one(Tel)))

        repr_states = empty(applied_s)
        for (s, v) in applied_s
            repr_s, repr_f = representative(s, ba)
            repr_s ∉ ba && continue

            vo = get(repr_states, repr_s, zero(Tel))
            repr_states[repr_s] = v * repr_f + vo
        end

        for (state2, v) in repr_states
            # `state1` is the state H was applied to, so `v * norm_factor` is <state2|H|state1>
            m = state_index(ba, state2)
            norm_factor = sqrt(ba.norms[m]/ ba.norms[n])
            push!(I_vec, m)
            push!(J_vec, n)
            push!(V_vec, v * norm_factor)
        end
    end

    # the size is given explicitly, so empty rows/columns keep the full basis dimension
    dim = length(_states(ba))
    H = sparse(I_vec, J_vec, V_vec, dim, dim)
    if check_hermitian
        anti = norm((H - H')/2)
        anti > tol * max(one(anti), norm(H)) && throw(
            ArgumentError("Hamiltonian is not Hermitian: Antihermitian part has norm $(anti / 2)")
        )
    end

    H
end
SparseArrays.sparse(H::AbstractOp, ba::SymBasis.Bases.Basis, bi::AbstractVector{<:Pair}=basis_info(H); kwargs...) = begin
    _check_basis(H, bi, ba)
    _symmetry_reduced_H_sparse(H, ba, bi; kwargs...)
end

# compiled apply in a symmetry sector

const OA = OperatorAlgebra

# code of one contribution: the term's partner state is looked up as in `apply!`
_basis_term(::Type{TB}) where {TB<:BaseInt} = (coef, shift) -> begin
    shift == 0 && return OA._vector_term(coef, 0)
    weight = :(conj(factor) * sqrt(ba.norms[n] / ba.norms[m]) * v[n])
    lookup = Expr(:block,
        :((partner, factor) = representative($TB($(OA._shifted(:state, shift))), ba)),
        :(n = state_index(ba, partner)),
        :(isnothing(n) ? zero(acc) : $(coef isa Expr ? :(c * $weight) : OA._product(coef, [weight]))))
    coef isa Expr ? Expr(:block, :(c = $coef), :(iszero(c) ? zero(acc) : $lookup)) : lookup
end

# the base is the last type parameter of a state
_base(ba::SymBasis.Bases.Basis) = last(eltype(_states(ba)).parameters)
_valuetype(ba::SymBasis.Bases.Basis) = fieldtype(eltype(_states(ba)), :value)

_compile_kernel(H::AbstractOp, ba::SymBasis.Bases.Basis, bi, max_combos::Integer) = begin
    Hd, bi = _todigitsites(H, bi)
    plain = OA._jw_expand(Hd, bi)
    Tfactor = isempty(_states(ba)) ? Bool : typeof(last(representative(first(_states(ba)), ba)))
    Tm = promote_type(OA._result_eltype(Hd, bi), Tfactor, typeof(sqrt(one(eltype(ba.norms)))))

    # digit 1 of a state is its least significant one
    bindings, contributions = OA._table_statements(plain, reverse(bi), max_combos;
        index0=:state, term=_basis_term(eltype(_states(ba))), position=OA.rawsite,
        stride_type=promote_type(_valuetype(ba), Int))
    contributions = _replace_index(contributions)

    kernel = quote
        function (v::AbstractVector)
            ba = $ba
            states = _states(ba)
            w = similar(v, promote_type($Tm, eltype(v)))
            $(bindings...)
            @inbounds for m in 1:$(length(_states(ba)))
                acc = zero(promote_type(eltype(w), eltype(v), $Tm))
                state = states[m].value
                $(contributions...)
                w[m] = acc
            end
            w
        end
    end
    code = only(OA._striplines(kernel).args)
    Core.eval(@__MODULE__, code), code, OA._nterms(plain), Tm
end

_compile_kernel!(H::AbstractOp, ba::SymBasis.Bases.Basis, bi, max_combos::Integer) = begin
    Hd, bi = _todigitsites(H, bi)
    plain = OA._jw_expand(Hd, bi)
    Tfactor = isempty(_states(ba)) ? Bool : typeof(last(representative(first(_states(ba)), ba)))
    Tm = promote_type(OA._result_eltype(Hd, bi), Tfactor, typeof(sqrt(one(eltype(ba.norms)))))

    # digit 1 of a state is its least significant one
    bindings, contributions = OA._table_statements(plain, reverse(bi), max_combos;
        index0=:state, term=_basis_term(eltype(_states(ba))), position=OA.rawsite,
        stride_type=promote_type(_valuetype(ba), Int))
    contributions = _replace_index(contributions)

    kernel = quote
        function (w::AbstractVector, v::AbstractVector)
            ba = $ba
            states = _states(ba)
            $(bindings...)
            @inbounds for m in 1:$(length(_states(ba)))
                acc = zero(promote_type(eltype(w), eltype(v), $Tm))
                state = states[m].value
                $(contributions...)
                w[m] = acc
            end
            w
        end
    end
    code = only(OA._striplines(kernel).args)
    Core.eval(@__MODULE__, code), code, OA._nterms(plain), Tm
end

_compile_kernel_threads(H::AbstractOp, ba::SymBasis.Bases.Basis, bi, threads::Integer, max_combos::Integer) = begin
    Hd, bi = _todigitsites(H, bi)
    plain = OA._jw_expand(Hd, bi)
    Tfactor = isempty(_states(ba)) ? Bool : typeof(last(representative(first(_states(ba)), ba)))
    Tm = promote_type(OA._result_eltype(Hd, bi), Tfactor, typeof(sqrt(one(eltype(ba.norms)))))

    # digit 1 of a state is its least significant one
    bindings, contributions = OA._table_statements(plain, reverse(bi), max_combos;
        index0=:state, term=_basis_term(eltype(_states(ba))), position=OA.rawsite,
        stride_type=promote_type(_valuetype(ba), Int))
    contributions = _replace_index(contributions)
    chunks = Tuple(OA._chunks(length(_states(ba)), threads))

    kernel = quote
        function (v::AbstractVector)
            ba = $ba
            states = _states(ba)
            w = similar(v, promote_type($Tm, eltype(v)))
            @sync for (lo, hi) in $chunks
                Threads.@spawn let $(bindings...)
                    @inbounds for m in lo:hi
                        acc = zero(promote_type(eltype(w), eltype(v), $Tm))
                        state = states[m].value
                        $(contributions...)
                        w[m] = acc
                    end
                end
            end
            w
        end
    end
    code = only(OA._striplines(kernel).args)
    Core.eval(@__MODULE__, code), code, OA._nterms(plain), Tm
end

_compile_kernel_threads!(H::AbstractOp, ba::SymBasis.Bases.Basis, bi, threads::Integer, max_combos::Integer) = begin
    Hd, bi = _todigitsites(H, bi)
    plain = OA._jw_expand(Hd, bi)
    Tfactor = isempty(_states(ba)) ? Bool : typeof(last(representative(first(_states(ba)), ba)))
    Tm = promote_type(OA._result_eltype(Hd, bi), Tfactor, typeof(sqrt(one(eltype(ba.norms)))))

    # digit 1 of a state is its least significant one
    bindings, contributions = OA._table_statements(plain, reverse(bi), max_combos;
        index0=:state, term=_basis_term(eltype(_states(ba))), position=OA.rawsite,
        stride_type=promote_type(_valuetype(ba), Int))
    contributions = _replace_index(contributions)
    chunks = Tuple(OA._chunks(length(_states(ba)), threads))

    kernel = quote
        function (w::AbstractVector, v::AbstractVector)
            ba = $ba
            states = _states(ba)
            @sync for (lo, hi) in $chunks
                Threads.@spawn let $(bindings...)
                    @inbounds for m in lo:hi
                        acc = zero(promote_type(eltype(w), eltype(v), $Tm))
                        state = states[m].value
                        $(contributions...)
                        w[m] = acc
                    end
                end
            end
            w
        end
    end
    code = only(OA._striplines(kernel).args)
    Core.eval(@__MODULE__, code), code, OA._nterms(plain), Tm
end

# v[i] -> v[m] in the diagonal terms
_replace_index(x) = x === :i ? :m : x
_replace_index(ex::Expr) = Expr(ex.head, map(_replace_index, ex.args)...)
_replace_index(xs::Vector) = Any[_replace_index(x) for x in xs]

OA._summarize(ba::SymBasis.Bases.Basis) = Text(repr(ba; context=:compact => true))

OperatorAlgebra.compile_apply(H::AbstractOp, ba::SymBasis.Bases.Basis, bi::AbstractVector{<:Pair}=basis_info(H); threads::Integer=1, max_combos::Integer=65536) = begin
    threads >= 1 || throw(ArgumentError("threads must be at least 1, got $threads."))
    max_combos >= 1 || throw(ArgumentError("max_combos must be at least 1, got $max_combos."))
    _check_basis(H, bi, ba)

    kernel, code, nterms, Tm = threads == 1 ? _compile_kernel(H, ba, bi, max_combos) :
                               _compile_kernel_threads(H, ba, bi, threads, max_combos)
    F, dim = typeof(kernel), length(_states(ba))
    threads == 1 ? OA.CompiledApply{F,Tm}(kernel, code, nterms, dim) :
    OA.ThreadedCompiledApply{F,Tm}(kernel, code, nterms, dim, threads)
end

OperatorAlgebra.compile_apply!(H::AbstractOp, ba::SymBasis.Bases.Basis, bi::AbstractVector{<:Pair}=basis_info(H); threads::Integer=1, max_combos::Integer=65536) = begin
    threads >= 1 || throw(ArgumentError("threads must be at least 1, got $threads."))
    max_combos >= 1 || throw(ArgumentError("max_combos must be at least 1, got $max_combos."))
    _check_basis(H, bi, ba)

    kernel, code, nterms, _ = threads == 1 ? _compile_kernel!(H, ba, bi, max_combos) :
                              _compile_kernel_threads!(H, ba, bi, threads, max_combos)
    F, dim = typeof(kernel), length(_states(ba))
    threads == 1 ? OA.CompiledApplyInPlace{F}(kernel, code, nterms, dim) :
    OA.ThreadedCompiledApplyInPlace{F}(kernel, code, nterms, dim, threads)
end

end