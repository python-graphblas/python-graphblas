#!/usr/bin/env python
"""Run random programs on SuiteSparse:GraphBLAS and on the reference backend, and compare them.

    $ python scripts/compare_backends.py --seconds 600
    $ python scripts/compare_backends.py --seconds 600 --threads   # small objects use 4 threads too

A program is a list of statements, such as ``v1(M2.S, replace) << A1 @ v3``. Each backend runs it in
a process of its own, so a crash is a result like any other. If an error, an entry or a value
differs, one backend is wrong. The program is then made shorter for as long as the backends differ,
and printed, unless one like it was printed before. The same ``--seed`` gives the same programs.

Not every difference is a bug: floats may be rounded differently, and an overflow or NaN can depend
on the order of a sum or product. User-defined types and functions, complex numbers and the methods
of ``.ss`` are not in the programs.
"""

import argparse
import multiprocessing
import random
import re
import time
from collections import Counter

import numpy as np

DTYPES = ["BOOL", "INT8", "INT32", "INT64", "UINT64", "FP32", "FP64"]
BINARY = ["plus", "times", "min", "max", "first", "second", "minus", "eq", "lt", "land", "lor"]
MONOID = ["plus", "times", "min", "max", "lor", "land"]
UNARY = ["identity", "ainv", "abs", "lnot", "one"]
SEMIRING = ["plus_times", "min_plus", "max_first", "min_second", "plus_pair", "lor_land"]
POSITIONAL = ["tril", "triu", "diag", "offdiag", "rowle", "rowgt", "colle", "colgt"]
INDEXOP = ["rowindex", "colindex", "diagindex", "tril", "diag"]
HUGE = 2**40
TIMEOUT = 20  # seconds for one program
HEADER = """\
import graphblas as gb

gb.init({backend!r}, blocking=False)
from graphblas import Matrix, Vector, binary, indexunary, monoid, replace, select, semiring, unary


def store(A, sparsity, orientation):
    if gb.backend == "suitesparse":
        A.ss.config["format"] = orientation
        A.ss.config["sparsity_control"] = sparsity

"""
THREADS = """
gb.ss.config["nthreads"] = 4
gb.ss.config["chunk"] = 1
"""

# Parts of a statement to leave out: arguments of an output, defaults, and what turns a mask
SIMPLER = [
    (r", binary\.\w+(?=\)(\[.*\])? <<)", ""),
    (r"\(binary\.\w+\)(?=(\[.*\])? <<)", ""),
    (r", replace", ""),
    (r", left_default=\d, right_default=\d", ""),
    (r"~", ""),
    (r"\.V\b", ".S"),
    (r"\.T\b", ""),
]


class Generator:
    """Make a random program, and keep the shape and type of each object that it makes."""

    def __init__(self, seed):
        self.r = r = random.Random(seed)
        # A Vector may be huge, since it needs memory only for its entries. A Matrix may not
        self.is_huge = r.random() < 0.2
        self.sizes = [HUGE] if self.is_huge else r.sample([1, 2, 3, 5, 8, 20, 40], 2)
        self.dtypes = r.sample(DTYPES, r.choice([1, 2]))
        self.density = r.choice([0.1, 0.5, 0.9, 1.0])
        self.objects = {}  # name: (shape, dtype)
        self.lines = []
        for _ in range(r.choice([2, 4, 8, 12])):
            r.choice([self.update] * 4 + [self.assign] * 2 + [self.elements, self.result])()

    def value(self, dtype):
        if dtype == "BOOL":
            return self.r.choice([True, True, False])
        values = [0, 1, 1, 2, 3, 5] if dtype == "UINT64" else [0, 1, 1, 2, -1, -3]
        return self.r.choice(values + [0.5] * (dtype[0] == "F"))

    def pool(self, size):
        if size == HUGE:  # some are equal to another in their lower 32 bits
            return [k + high for k in (0, 1, 2, 3, 5, 8) for high in (0, 2**32, HUGE // 2)]
        return range(size)

    def picks(self, size, count):
        """Return distinct indices: sorted, in two sorted pieces, or in random order."""
        r = self.r
        pool = self.pool(size)
        rv = sorted(r.sample(pool, min(count, len(pool))))
        how = r.random()
        if how < 0.3:
            r.shuffle(rv)
        elif how < 0.6 and rv:
            k = r.randrange(len(rv))
            rv = rv[k:] + rv[:k]
        return rv

    def extract(self, size, count):
        """Return the text of ``count`` indices to extract, which may have repeats."""
        if size == count and (size == HUGE or self.r.random() < 0.5):
            return ":"
        rv = [self.r.choice(self.pool(size)) for _ in range(count)]
        return str(sorted(rv) if self.r.random() < 0.5 else rv)

    def new(self, shape):
        """Make an object with entries."""
        r = self.r
        dtype = r.choice(self.dtypes)
        name = f"{'vA'[len(shape) - 1]}{len(self.objects) + 1}"
        if self.is_huge:
            cells = [(i,) for i in self.picks(HUGE, r.randint(0, 8))]
        else:
            density = r.choice([self.density, self.density, 0, 0.02, 1])
            cells = [cell for cell in np.ndindex(*shape) if r.random() < density]
            if r.random() < 0.5 and cells:  # in two sorted pieces
                k = r.randrange(len(cells))
                cells = cells[k:] + cells[:k]
        dup_op = ""
        if len(cells) > 1 and r.random() < 0.2:  # an index that is given twice
            k = r.randrange(1, len(cells))
            cells.insert(k, cells[k - 1])
            dup_op = f", dup_op=binary.{r.choice(['plus', 'min'])}" if r.random() < 0.7 else ""
        columns = [[cell[k] for cell in cells] for k in range(len(shape))]
        same = r.random() < 0.2 and not dup_op  # all entries have the same value
        values = self.value(dtype) if same else [self.value(dtype) for _ in cells]
        sizes = f"size={shape[0]}" if len(shape) == 1 else f"nrows={shape[0]}, ncols={shape[1]}"
        kind = "Vector" if len(shape) == 1 else "Matrix"
        text = f"{', '.join(map(str, columns))}, {values}, {dtype!r}, {sizes}{dup_op}"
        self.lines.append(f"{name} = {kind}.from_coo({text})")
        if len(shape) == 2 and r.random() < 0.6:
            sparsity = r.choice(["auto", "hypersparse", "sparse", "bitmap"])
            self.lines.append(f"store({name}, {sparsity!r}, {r.choice(['by_row', 'by_col'])!r})")
        self.objects[name] = (shape, dtype)
        return name

    def get(self, shape):
        """Return the name of an object of this shape. In rare cases the shape is wrong."""
        if self.r.random() < 0.01 and not self.is_huge:
            shape = (shape[0] + 1, *shape[1:])
        names = [name for name, (other, _) in self.objects.items() if other == shape]
        if names and self.r.random() < 0.8:
            return self.r.choice(names)
        return self.new(shape)

    def operand(self, shape):
        """Return an object of this shape, or the transpose of a Matrix."""
        if len(shape) == 2 and self.r.random() < 0.3:
            return self.get(shape[::-1]) + ".T"
        return self.get(shape)

    def shape(self):
        is_vector = self.is_huge or self.r.random() < 0.4
        return tuple(self.r.choice(self.sizes) for _ in range(1 if is_vector else 2))

    def params(self, shape, name=None):
        """Return a random mask, accumulator and replace, as in ``(v1.S, binary.plus, replace)``."""
        r = self.r
        params = []
        if r.random() < 0.6:
            mask = name if name and r.random() < 0.15 else self.get(shape)
            mask_shape, dtype = self.objects[mask]
            # SuiteSparse takes -0.0 as true, and may accept a wrong shape if all values are 0
            can_use_values = dtype[0] != "F" and mask_shape == shape
            invert = "~" if r.random() < 0.25 else ""
            params.append(f"{invert}{mask}.{r.choice('SSV') if can_use_values else 'S'}")
            if r.random() < 0.4:
                params.append("replace")
        if r.random() < 0.4:
            params.append(f"binary.{r.choice(BINARY)}")
        return f"({', '.join(params)})" if params else ""

    def expression(self, shape):
        r = self.r
        op, unary = f"binary.{r.choice(BINARY)}", f"unary.{r.choice(UNARY)}"
        x = self.operand(shape)
        y = x if r.random() < 0.15 else self.operand(shape)
        choices = [
            f"{op}({x} & {y})",
            f"{op}({x} | {y})",
            f"{op}({x} | {y}, left_default={r.choice([0, 1])}, right_default={r.choice([0, 2])})",
            f"{x}.apply({unary})",
            f"{x}.apply({op}, right={self.value('INT8')})",
            f"{x}.select(select.value{r.choice(['ne', 'gt', 'le'])}, {r.choice([0, 1])})",
        ]
        if len(shape) == 2:
            choices.append(f"{x}.select(select.{r.choice(POSITIONAL)}, {r.randint(-2, 2)})")
            choices.append(f"{x}.apply(indexunary.{r.choice(INDEXOP)}, {r.randint(-2, 2)})")
            choices.append(f"{self.get(shape[::-1])}.T")
        if self.is_huge:
            return r.choice([*choices, f"{x}[:]"])
        inner = (r.choice(self.sizes),)
        if len(shape) == 2:
            m, n = (r.choice([d for d in range(1, k + 1) if k % d == 0]) for k in shape)
            other = self.operand((shape[0] // m, shape[1] // n))
            choices.append(f"{self.operand((m, n))}.kronecker({other}, {op})")
            m, n = r.choice(self.sizes), r.choice(self.sizes)
            index = f"{self.extract(m, shape[0])}, {self.extract(n, shape[1])}"
            choices.append(f"{self.operand((m, n))}[{index}]")
            product = f"{self.operand(shape[:1] + inner)} @ {self.operand(inner + shape[1:])}"
        elif r.random() < 0.5:
            product = f"{self.operand(shape + inner)} @ {self.get(inner)}"
            choices.append(
                f"{self.operand(shape + inner)}.reduce_rowwise(monoid.{r.choice(MONOID)})"
            )
        else:
            product = f"{self.get(inner)} @ {self.operand(inner + shape)}"
            choices.append(
                f"{self.operand(inner + shape)}.reduce_columnwise(monoid.{r.choice(MONOID)})"
            )
        if len(shape) == 1:
            size, k = r.choice(self.sizes), r.randrange(inner[0])
            index = self.extract(size, shape[0])
            choices.append(f"{self.get((size,))}[{index}]")
            choices.append(f"{self.operand((size, *inner))}[{index}, {k}]")
            choices.append(f"{self.operand((*inner, size))}[{k}, {index}]")
        choices += [f"semiring.{r.choice(SEMIRING)}({product})"] * 3
        return r.choice(choices)

    # Statements

    def update(self):
        shape = self.shape()
        name = self.get(shape)
        shape = self.objects[name][0]
        text = self.expression(shape)
        if self.r.random() < 0.1:
            text = self.r.choice(
                [f"{name}.apply(unary.identity)", f"{name}.select(select.valuele, 9)"]
            )
        self.lines.append(f"{name}{self.params(shape, name)} << {text}")

    def assign(self):
        """``C(M)[I, J] << A`` or ``C[I, J](M) << A``. A may be a scalar, and I or J a number."""
        r = self.r
        name = self.get(self.shape())
        shape, dtype = self.objects[name]
        texts, region = [], []
        line = r.randrange(2) if len(shape) == 2 and r.random() < 0.4 else None
        for axis, size in enumerate(shape):
            if axis == line:
                texts.append(str(r.randrange(size)))
            elif r.random() < 0.3 and size != HUGE:
                texts.append(":")
                region.append(size)
            else:
                picks = self.picks(size, r.randint(1, 4))
                texts.append(str(picks))
                region.append(len(picks))
        region, index = tuple(region), f"[{', '.join(texts)}]"
        if self.is_huge:
            value, is_inner = self.value(dtype), False
        else:
            value = self.value(dtype) if r.random() < 0.5 else self.operand(region)
            is_inner = r.random() < 0.3
        if is_inner:
            self.lines.append(f"{name}{index}{self.params(region)} << {value}")
        elif line is not None and r.random() < 0.5:  # the mask is for the row or column
            self.lines.append(f"{name}{self.params((shape[1 - line],))}{index} << {value}")
        else:
            self.lines.append(f"{name}{self.params(shape, name)}{index} << {value}")

    def elements(self):
        r = self.r
        name = self.get(self.shape())
        shape, dtype = self.objects[name]
        cells = [[self.picks(size, 1)[0] for size in shape] for _ in range(r.randint(1, 4))]
        if not self.is_huge and np.prod(shape) <= 40 and r.random() < 0.3:  # all, one by one
            cells = [list(cell) for cell in np.ndindex(*shape)]
            r.shuffle(cells)
        self.lines += [f"{name}{cell} = {self.value(dtype)}" for cell in cells]
        if r.random() < 0.6:
            self.lines.append(f"del {name}{r.choice(cells)}")

    def result(self):
        """Reduce an object to a scalar, or extract a few elements of a huge Vector."""
        r = self.r
        shape = self.shape()
        name = self.get(shape)
        if self.is_huge and r.random() < 0.5:
            text = f"{name}[{self.extract(HUGE, r.randint(1, 5))}]"
        else:
            method = "reduce" if len(shape) == 1 else "reduce_scalar"
            allow_empty = r.random() < 0.5
            text = f"{name}.{method}(monoid.{r.choice(MONOID)}, allow_empty={allow_empty})"
        self.lines.append(f"s{len(self.lines)} = {text}.new()")


# Run programs


def worker(backend, threads, connection):
    """Run each program that arrives, and send what it raised and the objects that it made."""
    import warnings

    warnings.simplefilter("ignore")
    is_ss = backend == "suitesparse"
    scope = {}
    exec(HEADER.format(backend=backend) + THREADS * (threads and is_ss), scope)
    gb = scope["gb"]
    connection.send(gb.ss.about["library_version"] if is_ss else None)

    def to_data(x):
        nvals = x.nvals
        if x.ndim == 0:
            return x.dtype.name, (), nvals, [], np.array([x.value] * nvals, x.dtype.np_type)
        if is_ss:
            from graphblas.core import NULL, lib

            check = lib.GxB_Matrix_fprint if x.ndim == 2 else lib.GxB_Vector_fprint
            if check(x._carg, NULL, lib.GxB_SILENT, NULL):
                return "an invalid object"
        *indices, values = x.to_coo()
        order = np.lexsort(indices[::-1])
        return x.dtype.name, x.shape, nvals, [i[order] for i in indices], values[order]

    while (lines := connection.recv()) is not None:
        env, errors = dict(scope), []
        for i, line in enumerate(lines):
            try:
                exec(line, env)
            except Exception as exc:
                errors.append((i, type(exc).__name__))
        objects = {k: x for k, x in env.items() if k not in scope}
        connection.send((errors, {name: to_data(x) for name, x in objects.items()}))


class Backend:
    """A process that runs programs. It is started again if it crashed or takes too long."""

    def __init__(self, name, threads=False):
        self.args = (name, threads)
        self.process = None

    def run(self, lines):
        if self.process is None:
            context = multiprocessing.get_context("spawn")
            self.connection, other = context.Pipe()
            args = (*self.args, other)
            self.process = context.Process(target=worker, args=args, daemon=True)
            self.process.start()
            other.close()
            self.version = self.connection.recv()
        try:
            self.connection.send(lines)
            if self.connection.poll(TIMEOUT):
                return self.connection.recv()
            problem = f"timeout after {TIMEOUT} seconds"
        except (EOFError, OSError):
            self.process.join(5)
            problem = f"crash, exit code {self.process.exitcode}"
        self.stop()
        return problem

    def stop(self):
        if self.process is not None:
            self.process.kill()
            self.process.join()
            self.process = None


def is_close(x, y):
    if x.dtype != y.dtype or x.dtype.kind != "f":
        return x.dtype == y.dtype and (x == y).all()
    tolerance = 1e-4 if x.dtype == np.float32 else 1e-9
    return np.allclose(x, y, rtol=tolerance, atol=tolerance, equal_nan=True)


def compare(x, y):
    """Return a text about the first difference between two results, or None."""
    for result, name in [(x, "SuiteSparse"), (y, "the reference")]:
        if isinstance(result, str):
            return f"program: {result} in {name}"
    if x[0] != y[0]:
        return f"errors: {x[0]} in SuiteSparse, {y[0]} in the reference"
    for name, a in x[1].items():
        b = y[1][name]
        if isinstance(a, str):
            return f"objects: {name} is {a} in SuiteSparse"
        if a[:3] != b[:3] or a[2] != len(a[4]):
            texts = [f"{t[0]}, shape {t[1]}, {t[2]} entries" for t in (a, b)]
            return f"objects: {name} is {texts[0]} in SuiteSparse, {texts[1]} in the reference"
        if any((i != j).any() for i, j in zip(a[3], b[3], strict=True)):
            return f"objects: {name} has entries at other indices"
        if not is_close(a[4], b[4]):
            k = next(k for k in range(a[2]) if not is_close(a[4][k : k + 1], b[4][k : k + 1]))
            index = [int(i[k]) for i in a[3]] or ""
            return f"objects: {name}{index} is {a[4][k]} in SuiteSparse, {b[4][k]} in the reference"
    return None


def shorten(lines, text, find):
    """Leave out statements, and parts of them, while there is a difference of the same kind."""
    kind = text.split(":")[0]

    def is_same(new_text):
        return new_text and new_text.split(":")[0] == kind and "NameError" not in new_text

    size = len(lines)
    while size:
        size = min(size, len(lines)) // 2 or 1
        n = len(lines)
        for i in reversed(range(0, n, size)):
            candidate = lines[:i] + lines[i + size :]
            if is_same(new_text := find(candidate)):
                lines, text = candidate, new_text
        if size == 1 and len(lines) == n:
            break
    for i in range(len(lines)):
        for part, new in SIMPLER:
            line = re.sub(part, new, lines[i], count=1)
            candidate = [*lines[:i], line, *lines[i + 1 :]]
            if line != lines[i] and is_same(new_text := find(candidate)):
                lines, text = candidate, new_text
    return lines, text


def get_kind(lines, text):
    """Return the last statement without names, types and numbers, to find programs like it."""
    line = lines[-1] if lines else ""
    for part, new in [
        (r"\b[vAs]\d+", "x"),
        (r"monoid\.\w+", "monoid"),
        (r"'\w+'", "dtype"),
        (r"-?\b\d+(\.\d+)?\b|True|False", "0"),
        (r"\[[0, :]*\]", "[...]"),
    ]:
        line = re.sub(part, new, line)
    return text.split(":")[0], line


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=random.randrange(10**9), help="the first one")
    parser.add_argument("--threads", action="store_true", help="use 4 threads for small objects")
    args = parser.parse_args()
    backends = [Backend("suitesparse", args.threads), Backend("reference")]

    def find(lines):
        return compare(*(backend.run(lines) for backend in backends))

    start, seed, kinds = time.time(), args.seed, Counter()
    while time.time() - start < args.seconds:
        lines = Generator(seed).lines
        text = find(lines)
        if seed == args.seed:
            version = ".".join(map(str, backends[0].version))
            print(
                f"# SuiteSparse:GraphBLAS {version}. For the other backend, use init('reference')"
            )
            print(HEADER.format(backend="suitesparse") + THREADS * args.threads)
        if text is not None:
            lines, text = shorten(lines, text, find)
            kinds[kind := get_kind(lines, text)] += 1
            if kinds[kind] == 1:
                print(f"# Seed {seed}, {time.time() - start:.0f} s: {text}")
                print("".join(f"{line}\n" for line in lines), flush=True)
        seed += 1
    for backend in backends:
        backend.stop()
    print(f"# {kinds.total()} of {seed - args.seed} programs differ, from seed {args.seed} on")
    for (what, line), count in kinds.most_common():
        print(f"# {count:5} {what}: {line}")
    return bool(kinds)


if __name__ == "__main__":
    raise SystemExit(main())
