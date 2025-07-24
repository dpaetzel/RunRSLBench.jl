module Utils

using Arrow
using DataFrames

export prefixnt, prefixdict, readarrowartifact, @showall

macro showall(arg)
    return quote
        show(stdout, "text/plain", $(esc(arg)))
    end
end

function nonprimitivetostring(value)
    # todo symbols are dropped this way
    # maybe serialize the julia way after all?
    # but i do not want to “optimize” rng and set it afterwards
    # maybe consider a blacklist of params for each algorithm
    if all(.!isa.(Ref(value), [Real, String, Bool]))
        return missing
    end
    return value
end

function check_param(dict1, dict2, k; name1="dict1", name2="dict2")
    if dict1[k] != dict2[k]
        @error """Mismatch between $name1 and $name2 at param "$k"
        - $name1[$k] = $(dict1[k])
        - $name2[$k] = $(dict2[k])
        """
    end
end

function prefixnt(nt, prefix)
    return NamedTuple(Symbol("$prefix$k") => v for (k, v) in pairs(nt))
end

function prefixdict(dict, prefix)
    return Dict("$prefix$k" => v for (k, v) in pairs(dict))
end

"""
    readarrowartifact(userhost, artifact_uri, fname)

Given an artifact URI and SSH login information (supplied to the `ssh` as the
`user@host` info), try to copy the given file to a local temporary file using
SSH, interpret it as an mmapped Arrow file and return that as a `DataFrame`.

# Important security notice

We put `userhost` directly into the `ssh` command where `user@hostname` is
typically put. While Julia's handling of backtick stuff leads to some
sanitization, this is probably unsafe nevertheless, so *don't expose this*.
"""
function readarrowartifact(userhost, artifact_uri, fname)
    fpath = "$artifact_uri/$fname"

    # Check whether the file exist.
    if !success(`ssh $userhost "test -f $fpath"`)
        error("file does not exist on the remote server")
    end

    # Create a temporary file.
    path, io = mktemp()

    # Copy from the remote path.
    open(`ssh $userhost "cat $fpath"`) do ssh_io
        return write(io, ssh_io)
    end
    close(io)

    df = DataFrame(Arrow.Table(path))
    return df
end

function readarrowartifact(artifact_uri, fname)
    fpath = "$artifact_uri/$fname"
    return DataFrame(Arrow.Table(fpath))
end

end # module Utils
