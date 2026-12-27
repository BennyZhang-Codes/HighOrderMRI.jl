"""
    rank_shared_schedule(nrank, ncha, nworker, schedule; primary_worker=1)

Partition the rank columns of each coil among encoding workers. For coil `c`,
concatenating `ranks[i][local_ranks[i, c]]` in `parties[c]` order gives `1:nrank`.
Inactive workers have local range `1:0`.

The primary worker takes the first `nrank ÷ nworker` columns on every coil.
Set `primary_worker=nothing` to share all columns among the encoding workers.
`:balanced` uses fixed disjoint blocks. `:coil_rank_compact` rotates the
rounding of block boundaries across coils. `:coil_rank` also pairs consecutive
non-primary workers, alternating odd and even coils within each pair. An
unpaired worker processes every coil.
"""
function rank_shared_schedule(
    nrank::Int, ncha::Int, nworker::Int, schedule::Symbol;
    primary_worker::Union{Nothing,Int}=1,
)
    1 <= nworker <= min(nrank, ncha) ||
        throw(ArgumentError("worker count must be between 1 and min(nrank, ncha)"))
    primary_worker === nothing || 1 <= primary_worker <= nworker ||
        throw(ArgumentError("invalid primary worker"))
    schedule in (:balanced, :coil_rank, :coil_rank_compact) ||
        throw(ArgumentError("invalid rank schedule $schedule"))

    width, remainder = divrem(nrank, nworker)
    reserved = primary_worker === nothing ? 0 : width
    peers = [i for i in 1:nworker if i != primary_worker]
    npeer = length(peers)
    group_size = schedule === :coil_rank ? 2 : 1
    parties = [Int[] for _ in 1:ncha]
    local_ranks = fill(1:0, nworker, ncha)
    for c in 1:ncha
        if primary_worker !== nothing
            push!(parties[c], primary_worker)
            local_ranks[primary_worker, c] = 1:reserved
        end
        stop = reserved
        for start in 1:group_size:npeer
            j = min(start + group_size - 1, npeer)
            i = peers[isodd(c) ? start : j]
            # Round the cumulative share at each boundary. Varying the rounding
            # offset over one cycle moves each boundary by at most one column.
            extra = schedule === :balanced ? min(j, remainder) :
                (j * remainder + npeer - mod1(c, npeer)) ÷ npeer
            lo = stop + 1
            stop = reserved + j * width + extra
            push!(parties[c], i)
            local_ranks[i, c] = lo:stop
        end
    end

    # The ranges above are global. Store only the columns touched by each
    # worker, then translate its coil ranges to indices into that local copy.
    ranks = Vector{UnitRange{Int}}(undef, nworker)
    for i in 1:nworker
        active = filter(!isempty, @view local_ranks[i, :])
        ranks[i] = minimum(first, active):maximum(last, active)
        for c in 1:ncha
            isempty(local_ranks[i, c]) && continue
            local_ranks[i, c] = local_ranks[i, c] .- (first(ranks[i]) - 1)
        end
    end
    return (; ranks, local_ranks, parties)
end
