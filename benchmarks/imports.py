"""Time the import and first use. asv runs the code of a ``timeraw_`` in a new process."""


class ImportTiming:
    def timeraw_import(self):
        return "import graphblas"

    def timeraw_init(self):
        return "import graphblas as gb; gb.init()"

    def timeraw_first_operator(self):
        return "import graphblas as gb; gb.binary.plus"

    def timeraw_first_matrix(self):
        return "import graphblas as gb; gb.Matrix.from_coo([0], [0], [1.0])"
