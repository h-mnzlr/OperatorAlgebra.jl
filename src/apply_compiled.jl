# Compiled apply: generates a specialized kernel for one fixed operator.

_isdiag(mat::AbstractMatrix) =
    all(iszero(mat[i, j]) for i in axes(mat, 1), j in axes(mat, 2) if i != j)

_walk_column(op::Op, d, st, k) =
    for r in 0:size(op.mat, 1)-1
        iszero(op.mat[r+1, d+1]) && continue
        k(merge(st, (coef=st.coef * op.mat[r+1, d+1], digits=Base.ImmutableDict(st.digits, op.site => r))))
    end

_walk(op::Op, st, k) = begin
    stride, dim = _stride_and_dim(op.site, st.bi, st.stride_type)
    pos = st.position(op.site)
    size(op.mat) == (dim, dim) || throw(DimensionMismatch(
        "Operator matrix at site $(op.site) is $(size(op.mat, 1))×$(size(op.mat, 2)), but the basis assigns dimension $dim."))

    d = get(st.digits, op.site, nothing)
    isnothing(d) || return _walk_column(op, d, st, k)
    _isid(op.mat) && return k(st)
    if _isdiag(op.mat)
        diag = (site=op.site, pos=pos, stride=stride, vals=ntuple(j -> op.mat[j, j], dim))
        return k(merge(st, (diags=(st.diags..., diag),)))
    end

    combos = st.combos * dim
    combos <= st.max_combos || throw(ArgumentError(
        "compile_apply: a term branches over more than max_combos=$(st.max_combos) local " *
        "basis combinations of its non-diagonal sites. Generated code is exponential in " *
        "the number of such sites (diagonal sites, e.g. an uncancelled exchange_string " *
        "tail, are cheap and don't count here). Use `apply`/`apply!` instead (no " *
        "term-width cost), or pass a larger `max_combos` to `compile_apply`."))
    for d in 0:dim-1
        fixed = Base.ImmutableDict(st.fixed, op.site => (pos=pos, stride=stride, dim=dim, from=d))
        digits = Base.ImmutableDict(st.digits, op.site => d)
        _walk_column(op, d, merge(st, (combos=combos, fixed=fixed, digits=digits)), k)
    end
end

# rightmost factor first
_walk(oc::OpChain, st, k) = _walk_chain(oc.ops, length(oc.ops), st, k)
_walk_chain(ops, n, st, k) =
    n == 0 ? k(st) : _walk(ops[n], st, st2 -> _walk_chain(ops, n - 1, st2, k))

_walk(os::OpSum, st, k) = foreach(o -> _walk(o, st, k), os.ops)

# a diagonal factor with a single non-zero entry, next to off-diagonal factors, fixes its site
_leaf(st) = begin
    sites = Any[(pos=f.pos, stride=f.stride, dim=f.dim, from=f.from, to=st.digits[site]) for (site, f) in st.fixed]
    coef = st.coef
    lookups = []
    for diag in st.diags
        f = get(st.fixed, diag.site, nothing)
        isnothing(f) ? push!(lookups, (pos=diag.pos, stride=diag.stride, vals=diag.vals)) : (coef *= diag.vals[f.from+1])
    end
    if !isempty(sites)
        for lookup in lookups
            count(!iszero, lookup.vals) == 1 || continue
            any(s -> s.pos == lookup.pos, sites) && continue
            d = findfirst(!iszero, lookup.vals) - 1
            push!(sites, (pos=lookup.pos, stride=lookup.stride, dim=length(lookup.vals), from=d, to=d))
        end
        remaining = []
        for lookup in lookups
            i = findfirst(s -> s.pos == lookup.pos, sites)
            isnothing(i) ? push!(remaining, lookup) : (coef *= lookup.vals[sites[i].from+1])
        end
        lookups = remaining
    end
    sort!(sites; by=s -> s.pos)
    sort!(lookups; by=l -> l.pos)
    (sites=sites, coef=coef, lookups=lookups)
end

# leaves grouped by the sites they fix, as `[(pos, stride, dim), ...] => leaves`; strides are
# of type `stride_type`
_leaf_groups(op::AbstractOp, bi, max_combos; stride_type::Type=Int,
    position=site -> findfirst(p -> isequal(first(p), site), bi)) = begin
    Key = Vector{Tuple{Int,stride_type,Int}}
    groups = Pair{Key,Vector{Any}}[]
    index = Dict{Key,Int}()
    st = (bi=bi, max_combos=max_combos, position=position, stride_type=stride_type, coef=true, diags=(), combos=1,
        fixed=Base.ImmutableDict{Any,Any}(), digits=Base.ImmutableDict{Any,Int}())
    _walk(op, st, st -> begin
        leaf = _leaf(st)
        iszero(leaf.coef) && return
        key = eltype(Key)[(s.pos, s.stride, s.dim) for s in leaf.sites]
        g = get!(index, key) do
            push!(groups, key => Any[])
            length(groups)
        end
        push!(last(groups[g]), leaf)
    end)
    groups
end

# names in the generated code

_stride(pos) = Symbol(:stride, pos)

_lookupname(lookup) = Symbol(lookup.vals == (1, -1) ? :sign : :diag, lookup.pos)

# expression building

_times(n, x) = n == 1 ? x : :($n * $x)

_product(coef, factors) = begin
    e = foldl((a, b) -> :($a * $b), factors)
    isone(coef) ? e : coef == -1 ? :(-$e) : :($coef * $e)
end

_sum(summands) = length(summands) == 1 ? only(summands) : Expr(:call, :+, summands...)

# quoted code without the line numbers of this file
_striplines(x) = x
_striplines(ex::Expr) = begin
    args = Any[_striplines(a) for a in ex.args if !(a isa LineNumberNode) || ex.head == :macrocall]
    ex.head == :macrocall && (args[2] = nothing)
    Expr(ex.head, args...)
end

_digit(pos) = Symbol(:digit, pos)

# (from - to) . strides, written in the stride names
_shift(key, from, to) = begin
    expr = 0
    for ((pos, _, _), d) in zip(key, from .- to)
        d == 0 && continue
        term = _times(abs(d), _stride(pos))
        expr = expr == 0 ? (d > 0 ? term : :(-$term)) : d > 0 ? :($expr + $term) : :($expr - $term)
    end
    expr
end

_shifted(index, shift) =
    shift == 0 ? index : shift isa Expr && shift.head == :call && shift.args[1] == :- && length(shift.args) == 2 ?
                 :($index - $(shift.args[2])) : :($index + $shift)

# coef * v[i + shift]
_vector_term(coef, shift) = begin
    value = :(v[$(_shifted(:i, shift))])
    coef isa Expr ? :($coef * $value) : _product(coef, [value])
end

# acc += op[i, j] * v[j] for every operator: coefficient and partner shift are read from tables
# indexed by the digits of the 0-based state `index0` on the operator's sites; `term(coef, shift)`
# is the code of one contribution
_table_statements(op::AbstractOp, bi, max_combos; index0=:i0, term=_vector_term, stride_type::Type=Int, kwargs...) = begin
    sites = Dict{Int,Tuple{stride_type,Int}}()
    tables = Any[]
    names = Pair{Any,Symbol}[]
    name(lookup) = begin
        i = findfirst(p -> first(p) == lookup, names)
        isnothing(i) || return last(names[i])
        taken = count(p -> first(p).pos == lookup.pos, names)
        sites[lookup.pos] = (lookup.stride, length(lookup.vals))
        push!(names, lookup => (taken == 0 ? _lookupname(lookup) : Symbol(_lookupname(lookup), :_, taken + 1)))
        last(names[end])
    end
    contributions = Any[]
    for (key, leaves) in _leaf_groups(op, bi, max_combos; stride_type, kwargs...)
        for (pos, stride, dim) in key
            sites[pos] = (stride, dim)
        end
        label = join((pos for (pos, _, _) in key), "_")
        weights = [prod(dim for (_, _, dim) in key[j+1:end]; init=1) for j in eachindex(key)]
        row = isempty(key) ? nothing : length(key) == 1 ? _digit(key[1][1]) : Symbol(:row, label)
        length(key) > 1 &&
            push!(contributions, :($row = $(_sum([_times(weight, _digit(pos)) for ((pos, _, _), weight) in zip(key, weights)]))))
        todigits(r) = [mod(div(r, weight), dim) for ((_, _, dim), weight) in zip(key, weights)]

        lookupsets = unique(leaf.lookups for leaf in leaves)
        ntables = 0
        for lookups in lookupsets
            rows = [Pair{Vector{Int},Any}[] for _ in 1:prod(dim for (_, _, dim) in key; init=1)]
            for leaf in leaves
                leaf.lookups == lookups || continue
                from = [s.from for s in leaf.sites]
                entries = rows[sum([s.to for s in leaf.sites] .* weights; init=0)+1]
                k = findfirst(e -> first(e) == from, entries)
                isnothing(k) ? push!(entries, from => leaf.coef) : (entries[k] = from => last(entries[k]) + leaf.coef)
            end
            foreach(entries -> filter!(e -> !iszero(last(e)), entries), rows)
            T = promote_type((typeof(last(e)) for entries in rows for e in entries)...)
            summands = Any[]
            for k in 1:maximum(length, rows)
                suffix = ntables == 0 ? "" : string('a' + ntables)
                ntables += 1
                coefs = [k <= length(entries) ? convert(T, last(entries[k])) : zero(T) for entries in rows]
                shifts = Any[k <= length(entries) ? _shift(key, first(entries[k]), todigits(r - 1)) : 0 for (r, entries) in enumerate(rows)]
                replace!(shifts, 0 => zero(stride_type))
                shift = first(shifts)
                if !_allequal(shifts)
                    shiftname = Symbol(:shift, label, suffix)
                    push!(tables, :($shiftname = $(Expr(:tuple, shifts...))))
                    shift = :($shiftname[$row+1])
                end
                coef = first(coefs)
                if !_allequal(coefs)
                    coefname = Symbol(:coef, label, suffix)
                    push!(tables, :($coefname = $(Tuple(coefs))))
                    coef = :($coefname[$row+1])
                end
                push!(summands, term(coef, shift))
            end
            isempty(summands) || push!(contributions, :(acc += $(_product(true, Any[map(name, lookups)..., _sum(summands)]))))
        end
    end

    positions = sort!(collect(keys(sites)))
    digits = [:($(_digit(pos)) = $(sites[pos][1] == 1 ? :(mod($index0, $(sites[pos][2]))) :
                                   :(mod(div($index0, $(_stride(pos))), $(sites[pos][2])))))
              for pos in positions]
    factors = [:($sym = $(lookup.vals)[$(_digit(lookup.pos))+1]) for (lookup, sym) in sort!(names; by=p -> first(p).pos)]
    bindings = Any[(:($(_stride(pos)) = $(sites[pos][1])) for pos in positions)..., tables...]
    bindings, Any[digits..., factors..., contributions...]
end

_allequal(xs) = all(==(first(xs)), xs)

_nterms(::Op) = 1
_nterms(os::OpSum) = sum(_nterms, os.ops; init=0)
_nterms(oc::OpChain) = prod(_nterms, oc.ops; init=1)

_chunks(N, nchunks) = begin
    nchunks = min(nchunks, N)
    bounds = round.(Int, range(0, N; length=nchunks + 1))
    [(bounds[k] + 1, bounds[k+1]) for k in 1:nchunks]
end

_compile_kernel(op::AbstractOp, bi, max_combos::Integer) = begin
    # tagged sites are resolved into explicit string factors first
    plain = _jw_expand(op, bi)
    bindings, contributions = _table_statements(plain, bi, max_combos)
    Tm = _result_eltype(op, bi)

    kernel = quote
        function (v::AbstractVector)
            w = similar(v, promote_type($Tm, eltype(v)))
            $(bindings...)
            @inbounds for i in 1:$(basisdim(bi))
                acc = zero(promote_type(eltype(w), eltype(v), $Tm))
                i0 = (i - 1) % UInt
                $(contributions...)
                w[i] = acc
            end
            w
        end
    end
    code = only(_striplines(kernel).args)
    Core.eval(@__MODULE__, code), code, _nterms(plain)
end

_compile_kernel!(op::AbstractOp, bi, max_combos::Integer) = begin
    # tagged sites are resolved into explicit string factors first
    plain = _jw_expand(op, bi)
    bindings, contributions = _table_statements(plain, bi, max_combos)
    Tm = _result_eltype(op, bi)

    kernel = quote
        function (w::AbstractVector, v::AbstractVector)
            $(bindings...)
            @inbounds for i in 1:$(basisdim(bi))
                acc = zero(promote_type(eltype(w), eltype(v), $Tm))
                i0 = (i - 1) % UInt
                $(contributions...)
                w[i] = acc
            end
            w
        end
    end
    code = only(_striplines(kernel).args)
    Core.eval(@__MODULE__, code), code, _nterms(plain)
end

_compile_kernel_threads(op::AbstractOp, bi, threads::Integer, max_combos::Integer) = begin
    # tagged sites are resolved into explicit string factors first
    plain = _jw_expand(op, bi)
    bindings, contributions = _table_statements(plain, bi, max_combos)
    chunks = Tuple(_chunks(basisdim(bi), threads))
    Tm = _result_eltype(op, bi)

    kernel = quote
        function (v::AbstractVector)
            w = similar(v, promote_type($Tm, eltype(v)))
            @sync for (lo, hi) in $chunks
                Threads.@spawn let $(bindings...)
                    @inbounds for i in lo:hi
                        acc = zero(promote_type(eltype(w), eltype(v), $Tm))
                        i0 = (i - 1) % UInt
                        $(contributions...)
                        w[i] = acc
                    end
                end
            end
            w
        end
    end
    code = only(_striplines(kernel).args)
    Core.eval(@__MODULE__, code), code, _nterms(plain)
end

_compile_kernel_threads!(op::AbstractOp, bi, threads::Integer, max_combos::Integer) = begin
    # tagged sites are resolved into explicit string factors first
    plain = _jw_expand(op, bi)
    bindings, contributions = _table_statements(plain, bi, max_combos)
    chunks = Tuple(_chunks(basisdim(bi), threads))
    Tm = _result_eltype(op, bi)

    kernel = quote
        function (w::AbstractVector, v::AbstractVector)
            @sync for (lo, hi) in $chunks
                Threads.@spawn let $(bindings...)
                    @inbounds for i in lo:hi
                        acc = zero(promote_type(eltype(w), eltype(v), $Tm))
                        i0 = (i - 1) % UInt
                        $(contributions...)
                        w[i] = acc
                    end
                end
            end
            w
        end
    end
    code = only(_striplines(kernel).args)
    Core.eval(@__MODULE__, code), code, _nterms(plain)
end

_check_len(v, N, label) = length(v) == N || throw(DimensionMismatch(
    "$label vector of length $(length(v)) does not match basis of total dimension $N."))

struct CompiledApply{F,Tm} <: Function
    kernel::F
    code::Expr
    nterms::Int
    dim::Int
end

struct ThreadedCompiledApply{F,Tm} <: Function
    kernel::F
    code::Expr
    nterms::Int
    dim::Int
    threads::Int
end

struct CompiledApplyInPlace{F} <: Function
    kernel::F
    code::Expr
    nterms::Int
    dim::Int
end

struct ThreadedCompiledApplyInPlace{F} <: Function
    kernel::F
    code::Expr
    nterms::Int
    dim::Int
    threads::Int
end

const _CompiledAllocating{F,Tm} = Union{CompiledApply{F,Tm},ThreadedCompiledApply{F,Tm}}
const _CompiledInPlace = Union{CompiledApplyInPlace,ThreadedCompiledApplyInPlace}

# what `kernel_code` shows in place of a value held by the kernel; extensions add methods for
# the values their kernels hold
_summarize(x) = x
_summarize(ex::Expr) = Expr(ex.head, map(_summarize, ex.args)...)

kernel_code(c::Union{_CompiledAllocating,_CompiledInPlace}) = _summarize(c.code)

_threads(::Union{CompiledApply,CompiledApplyInPlace}) = 1
_threads(c::Union{ThreadedCompiledApply,ThreadedCompiledApplyInPlace}) = c.threads

"""
    compile_apply(op::AbstractOp, bi::AbstractVector{<:Pair}=basis_info(op);
                  threads::Integer=1, max_combos::Integer=65536)

Generate a specialized, allocating kernel for applying the fixed operator `op` to state
vectors over the Hilbert space described by `bi` (same conventions as [`apply`](@ref)).
Returns a callable `c` with one method, `c(v)`, which allocates and returns a new vector
with the element type promoted as needed, mirroring [`apply`](@ref). See
[`compile_apply!`](@ref) for the in-place version.

The kernel follows the structure of the operator explicitly: different ordering in sums and products
will result in different generated code representing the operator. The returned function is compiled
once on first use.

# Arguments
- `bi`: `site => dim` pairs defining the system, e.g. `basis_info(op)`.
- `threads`: number of tasks the application is split into, baked into the returned
  callable. Threading pays off for large Hilbert spaces; for small ones the task overhead
  dominates, so prefer `threads = 1` there.
- `max_combos`: cap on the number of local basis combinations a single term may branch
  over (the product of the dimensions of its non-diagonal sites). Terms wider than this
  raise an `ArgumentError`; either raise the cap (compilation gets slow and memory-hungry)
  or use [`apply`](@ref)/[`apply!`](@ref), which have no term-width cost.

Generated code grows with the local dimensions and the number of non-zero matrix elements,
so this is intended for the usual case of sparse local matrices.

# Examples
```julia
bi = [1 => 2, 2 => 2, 3 => 2]
H = Op(PAULI_X, 1) * Op(PAULI_X, 2) + 0.5 * Op(PAULI_Z, 3)
c = compile_apply(H, bi)
v = rand(ComplexF64, 8)
c(v) ≈ apply(H, v, bi)  # true
```

See also: [`compile_apply!`](@ref), [`apply`](@ref), [`apply!`](@ref), [`basis_info`](@ref)
"""
compile_apply(op::AbstractOp, bi::AbstractVector{<:Pair}=basis_info(op); threads::Integer=1, max_combos::Integer=65536) = begin
    threads >= 1 || throw(ArgumentError("threads must be at least 1, got $threads."))
    max_combos >= 1 || throw(ArgumentError("max_combos must be at least 1, got $max_combos."))
    kernel, code, nterms = threads == 1 ? _compile_kernel(op, bi, max_combos) :
                           _compile_kernel_threads(op, bi, threads, max_combos)
    F, Tm, dim = typeof(kernel), _result_eltype(op, bi), basisdim(bi)
    threads == 1 ? CompiledApply{F,Tm}(kernel, code, nterms, dim) :
    ThreadedCompiledApply{F,Tm}(kernel, code, nterms, dim, threads)
end

"""
    compile_apply!(op::AbstractOp, bi::AbstractVector{<:Pair}=basis_info(op); threads::Integer=1, max_combos::Integer=65536)

Generate a specialized, in-place kernel for applying the fixed operator `op` to state
vectors over the Hilbert space described by `bi` (same conventions as [`apply!`](@ref)).
Returns a callable `c!` with one method, `c!(w, v)`, which writes `op * v` into `w` (which
must not alias `v`) and returns it, mirroring [`apply!`](@ref); `v` is left untouched.
See [`compile_apply`](@ref) for more details.

# Examples
```julia
bi = [1 => 2, 2 => 2, 3 => 2]
H = Op(PAULI_X, 1) * Op(PAULI_X, 2) + 0.5 * Op(PAULI_Z, 3)
c! = compile_apply!(H, bi)
v = rand(ComplexF64, 8)
w = similar(v)
c!(w, v) ≈ apply(H, v, bi)  # true, and w === the returned value
```

See also: [`compile_apply`](@ref), [`apply`](@ref), [`apply!`](@ref), [`basis_info`](@ref)
"""
compile_apply!(op::AbstractOp, bi::AbstractVector{<:Pair}=basis_info(op); threads::Integer=1, max_combos::Integer=65536) = begin
    threads >= 1 || throw(ArgumentError("threads must be at least 1, got $threads."))
    max_combos >= 1 || throw(ArgumentError("max_combos must be at least 1, got $max_combos."))
    kernel, code, nterms = threads == 1 ? _compile_kernel!(op, bi, max_combos) :
                           _compile_kernel_threads!(op, bi, threads, max_combos)
    F, dim = typeof(kernel), basisdim(bi)
    threads == 1 ? CompiledApplyInPlace{F}(kernel, code, nterms, dim) :
    ThreadedCompiledApplyInPlace{F}(kernel, code, nterms, dim, threads)
end

(c::_CompiledAllocating{F,Tm})(v::AbstractVector) where {F,Tm} = begin
    _check_len(v, c.dim, "Input")
    T = promote_type(Tm, eltype(v))
    Base.invokelatest(c.kernel, v)::Base.promote_op(similar, typeof(v), Type{T})
end

(c::_CompiledInPlace)(w::AbstractVector, v::AbstractVector) = begin
    _check_len(v, c.dim, "Input")
    _check_len(w, c.dim, "Output")
    Base.mightalias(w, v) && throw(ArgumentError(
        "Output and input vectors must not alias; use `compile_apply` for the allocating form."))
    Base.invokelatest(c.kernel, w, v)
    w
end

_show_compiled(io::IO, name, c) =
    print(io, name, "(", c.nterms, " terms, dim ", c.dim, ", ", _threads(c), _threads(c) == 1 ? " thread)" : " threads)")

Base.show(io::IO, c::_CompiledAllocating) = _show_compiled(io, "apply", c)
Base.show(io::IO, ::MIME"text/plain", c::_CompiledAllocating) = show(io, c)

Base.show(io::IO, c::_CompiledInPlace) = _show_compiled(io, "apply!", c)
Base.show(io::IO, ::MIME"text/plain", c::_CompiledInPlace) = show(io, c)
