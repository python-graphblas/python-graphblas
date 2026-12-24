#!/usr/bin/env python
"""Run random programs on SuiteSparse:GraphBLAS and on the reference backend, and compare them.

    $ python scripts/compare_backends.py --seconds 600
    $ python scripts/compare_backends.py --seconds 600 --threads   # small objects use 4 threads too

A program is a list of statements, such as ``v1(M2.S, replace) << A1 @ v3``. Each backend runs it in
a process of its own, so a crash is a result like any other. If an error, an entry or a value
differs, one backend is wrong. The program is then made shorter for as long as the backends differ,
and printed. The same ``--seed`` gives the same programs.

Not every difference is a bug: floats may be rounded differently, and an overflow or NaN can depend
on the order of a sum or product. User-defined types and functions, complex numbers and the methods
of ``.ss`` are not in the programs.
"""

import argparse
import multiprocessing
import random
import time

import numpy as np

DTYPES = ["BOOL", "INT8", "INT32", "INT64", "UINT64", "FP32", "FP64"]
BINARY = ["plus", "times", "min", "max", "first", "second", "minus", "eq", "lt", "land", "lor"]
MONOID = ["plus", "times", "min", "max", "lor", "land"]
UNARY = ["identity", "ainv", "abs", "lnot", "one"]
SEMIRING = ["plus_times", "min_plus", "max_first", "min_second", "plus_pair", "lor_land"]
POSITIONAL = ["tril", "triu", "diag", "offdiag", "rowle", "rowgt", "colle", "colgt"]
HUGE = 2**40
TIMEOUT = 20  # seconds for one program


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
            r.choice([self.update, self.update, self.assign, self.elements])()

    def value(self, dtype):
        if dtype == "BOOL":
            return self.r.choice([True, True, False])
        values = [0, 1, 1, 2, 3, 5] if dtype == "UINT64" else [0, 1, 1, 2, -1, -3]
        return self.r.choice(values + [0.5] * (dtype[0] == "F"))

    def picks(self, size, count):
        """Return distinct indices: sorted, in two sorted pieces, or in random order."""
        r = self.r
        if size == HUGE:  # some are equal to another in their lower 32 bits
            pool = [k + high for k in (0, 1, 2, 3, 5, 8) for high in (0, 2**32, HUGE // 2)]
        else:
            pool = range(size)
        rv = sorted(r.sample(pool, min(count, len(pool))))
        how = r.random()
        if how < 0.3:
            r.shuffle(rv)
        elif how < 0.6 and rv:
            k = r.randrange(len(rv))
            rv = rv[k:] + rv[:k]
        return rv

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
            choices.append(f"{self.get(shape[::-1])}.T")
        if self.is_huge:
            return r.choice(choices)
        inner = (r.choice(self.sizes),)
        if len(shape) == 2:
            product = f"{self.operand(shape[:1] + inner)} @ {self.operand(inner + shape[1:])}"
        elif r.random() < 0.5:
            product = f"{self.operand(shape + inner)} @ {self.get(inner)}"
            choices.append(
                f"{self.operand(shape + inner)}.reduce_rowwise(monoid.{r.choice(MONOID)})"
            )
        else:
            product = f"{self.get(inner)} @ {self.operand(inner + shape)}"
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
        """``C(M)[I, J] << A`` or ``C[I, J](M) << A``, where A may be a scalar."""
        r = self.r
        name = self.get(self.shape())
        shape, dtype = self.objects[name]
        texts, region = [], []
        for size in shape:
            if r.random() < 0.3 and size != HUGE:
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


# Run programs


def worker(backend, threads, connection):
    """Run each program that arrives, and send what it raised and the objects that it made."""
    import warnings

    import graphblas as gb

    gb.init(backend, blocking=False)
    is_ss = backend == "suitesparse"
    warnings.simplefilter("ignore")
    if threads and is_ss:
        gb.ss.config["nthreads"] = 4
        gb.ss.config["chunk"] = 1

    def store(A, sparsity, orientation):
        if is_ss:
            A.ss.config["format"] = orientation
            A.ss.config["sparsity_control"] = sparsity

    def to_data(x):
        if is_ss:
            from graphblas.core import NULL, lib

            check = lib.GxB_Matrix_fprint if x.ndim == 2 else lib.GxB_Vector_fprint
            if check(x._carg, NULL, lib.GxB_SILENT, NULL):
                return "an invalid object"
        nvals = x.nvals
        *indices, values = x.to_coo()
        order = np.lexsort(indices[::-1])
        return x.dtype.name, x.shape, nvals, [i[order] for i in indices], values[order]

    names = ["Matrix", "Vector", "binary", "monoid", "replace", "select", "semiring", "unary"]
    scope = {name: getattr(gb, name) for name in names} | {"store": store}
    while (lines := connection.recv()) is not None:
        env, errors = dict(scope), []
        for i, line in enumerate(lines):
            try:
                exec(line, env)
            except Exception as exc:
                errors.append((i, type(exc).__name__))
        objects = {k: x for k, x in env.items() if k not in scope and k != "__builtins__"}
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
    for result, name in [(x, "SuiteSparse"), (y, "reference")]:
        if isinstance(result, str):
            return f"{name}: {result}"
    if x[0] != y[0]:
        return f"errors: SuiteSparse {x[0]}, reference {y[0]}"
    for name, a in x[1].items():
        b = y[1][name]
        if isinstance(a, str):
            return f"objects: {name} is {a}"
        if a[:3] != b[:3] or a[2] != len(a[4]):
            return f"objects: {name} has {a[:3]} and {len(a[4])} values, reference {b[:3]}"
        if any((i != j).any() for i, j in zip(a[3], b[3], strict=True)):
            return f"objects: {name} has entries at other indices"
        if not is_close(a[4], b[4]):
            k = next(k for k in range(a[2]) if not is_close(a[4][k : k + 1], b[4][k : k + 1]))
            index = tuple(int(i[k]) for i in a[3])
            return f"objects: {name}{list(index)} is {a[4][k]}, reference {b[4][k]}"
    return None


def shorten(lines, text, find):
    """Leave out statements while there is still a difference of the same kind."""
    kind = text.split(":")[0]
    size = len(lines)
    while size:
        size = min(size, len(lines)) // 2 or 1
        n = len(lines)
        for i in reversed(range(0, n, size)):
            candidate = lines[:i] + lines[i + size :]
            new_text = find(candidate)
            if new_text and new_text.split(":")[0] == kind and "NameError" not in new_text:
                lines, text = candidate, new_text
        if size == 1 and len(lines) == n:
            break
    return lines, text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=random.randrange(10**9), help="the first one")
    parser.add_argument("--threads", action="store_true", help="use 4 threads for small objects")
    args = parser.parse_args()
    backends = [Backend("suitesparse", args.threads), Backend("reference")]

    def find(lines):
        return compare(*(backend.run(lines) for backend in backends))

    start, seed, found = time.time(), args.seed, 0
    while time.time() - start < args.seconds:
        lines = Generator(seed).lines
        if (text := find(lines)) is not None:
            found += 1
            lines, text = shorten(lines, text, find)
            print(f"seed {seed}, {time.time() - start:.0f} s: {text}")
            print("".join(f"    {line}\n" for line in lines), flush=True)
        seed += 1
    for backend in backends:
        backend.stop()
    print(f"{found} of {seed - args.seed} programs differ (seeds {args.seed} to {seed - 1})")
    return found > 0


if __name__ == "__main__":
    raise SystemExit(main())
