import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch, MagicMock
import video_eval as ve


class PilotTest(unittest.TestCase):
    def test_subset_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "test.zip"
            with zipfile.ZipFile(archive,"w") as z:
                for vid in "abc":
                    z.writestr("data/"+vid+".mp4", b"test")
            arrow = MagicMock()
            arrow.parquet.read_table.return_value.to_pylist.return_value = [
                {"videoID":vid,"question_id":vid+str(i)} for vid in "abc" for i in range(3)]
            with patch.dict("sys.modules",{"pyarrow":arrow,"pyarrow.parquet":arrow.parquet}), \
                 patch.object(ve,"fetch",return_value=archive):
                first = list(ve.samples(root,False))
                self.assertEqual([p.stem for p,_ in first],["a","b"])
                self.assertEqual(sum(len(r) for _,r in first),6)
                stamp = first[0][0].stat().st_mtime_ns
                self.assertEqual(list(ve.samples(root,False)),first)
                self.assertEqual(first[0][0].stat().st_mtime_ns,stamp)

    def test_completed_questions_skip_decoding(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"pilot"/"serial-v1"/"8"
            out.mkdir(parents=True)
            rows = []
            for i in range(6):
                row = dict(question_id=str(i),videoID=str(i//3),answer="A")
                rows.append(row)
                entry = dict(protocol="serial-v1",k=8,qid=str(i),video=row["videoID"],truth="A",
                             pred={key:"A" for key in ve.METHODS})
                (out/f"{i}.json").write_text(json.dumps(entry))
            torch = MagicMock()
            torch.__version__ = "mock"
            torch.cuda.get_device_name.return_value = "mock"
            torch.cuda.max_memory_allocated.return_value = 0
            modules = {name:MagicMock() for name in ("transformers","siglip","irreplaceability")}
            modules["torch"] = torch
            with patch.dict("sys.modules",modules),patch.dict("os.environ",GIFT_ROOT=tmp,GIFT_HFD="/unused/hfd.sh"), \
                 patch.object(ve,"model_source",side_effect=AssertionError("unexpected model load")), \
                 patch("sys.argv",["video_eval.py"]),patch.object(ve,"decode") as decode, \
                 patch.object(ve,"samples",return_value=iter([(root,rows[:3]),(root,rows[3:])])), \
                 patch("shutil.disk_usage",return_value=MagicMock(free=100*1024**3)),patch("builtins.print"):
                ve.main()
                decode.assert_not_called()
                self.assertEqual(json.loads((out/"summary.json").read_text())["n"],6)

    def test_hfd_backoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp)/"mock.sh"
            script.write_text("echo 'HTTP status code: 429' >&2\nexit 1\n")
            with patch.dict("os.environ", GIFT_HFD=str(script)), patch("builtins.print"), patch("time.sleep") as pause:
                with self.assertRaises(ve.subprocess.CalledProcessError):
                    ve.download("mock", Path(tmp)/"data")
                self.assertEqual([c.args[0] for c in pause.call_args_list],[60,300])
                script.write_text("exit 2\n")
                pause.reset_mock()
                with self.assertRaises(ve.subprocess.CalledProcessError):
                    ve.download("mock", Path(tmp)/"data")
                pause.assert_not_called()
