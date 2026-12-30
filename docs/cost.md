# Cost records

Certification records track calls, situations, classes, passes, discarded
work, hints and refinements. `cost.recording` keeps work on one thread
when counting it. The `costreport.main` function accepts an argument list
containing a trusted facts pickle and optional `--json`. JSON output
contains one record per state. The work counts do not establish proof scope.
