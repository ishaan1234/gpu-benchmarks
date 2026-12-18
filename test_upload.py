"""Integration checks with a disposable local remote, no GitHub writes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest

from upload import git, publish, read_reports


class UploadTests(unittest.TestCase):
    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote = root / "remote.git"
            git(root, "init", "--bare", str(remote))
            git(root, "init", "-q")
            git(root, "commit", "--allow-empty", "-m", "empty")
            git(root, "push", str(remote), "HEAD:refs/heads/results")
            url = remote.as_uri()
            reports = {"results.csv": b"a,b\n", "results.json": b"{}"}
            with ThreadPoolExecutor(2) as pool:
                jobs = [pool.submit(publish,url,str(i),reports) for i in (1,2)]
                for job in jobs:
                    job.result()
            before = git(remote, "rev-parse", "results")
            publish(url,"1",reports)
            self.assertEqual(before,git(remote, "rev-parse", "results"))
            with self.assertRaises(ValueError):
                publish(url,"1",dict(reports, extra=b"x"))
            self.assertEqual(git(remote,"ls-tree","-r","--name-only","results").splitlines(),
                             [f"runs/{i}/{name}" for i in (1,2) for name in reports])

    def test_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/"results"/"123"
            dest.mkdir(parents=True)
            (dest/"results.csv").write_text("a,b")
            (dest/"private.log").write_text("must stay local")
            path = dest/"results.json"
            for invalid in ('{}','{"complete":false,"job":"123","rows":[1]}',
                            '{"complete":true,"job":"456","rows":[1]}'):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    read_reports(root,"123")
            path.write_text('{"complete":true,"job":"123","rows":[1]}')
            self.assertEqual(set(read_reports(root,"123")),{"results.csv","results.json"})
            with self.assertRaises(ValueError):
                read_reports(root,"../123")


if __name__=="__main__":
    unittest.main()
