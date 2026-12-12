"""Run the local unit suite and preserve the outcome used by the delivery audit."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import unittest
from common import OUT, ROOT, save_json

def main():
    suite=unittest.defaultTestLoader.discover(str(ROOT/"tests"))
    log=OUT/"unit_tests.log"
    with log.open("w",encoding="utf8") as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    print(log.read_text(encoding="utf8"))
    record=dict(tests=result.testsRun,errors=len(result.errors),failures=len(result.failures),
                skips=len(result.skipped),ok=result.wasSuccessful())
    save_json(OUT/"unit_tests.json",record)
    if not result.wasSuccessful() or not result.testsRun:
        raise SystemExit(1)

if __name__=="__main__":
    main()
