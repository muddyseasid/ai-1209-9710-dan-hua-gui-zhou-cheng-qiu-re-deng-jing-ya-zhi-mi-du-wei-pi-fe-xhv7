.PHONY: test demo bench fault-replay serve

PYTHONPATH_VAL := src

test:
	PYTHONPATH=$(PYTHONPATH_VAL) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH_VAL) python3 -m hip_ball_density.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH_VAL) python3 -m hip_ball_density.cli bench --items 1500 --batch-size 50

fault-replay:
	PYTHONPATH=$(PYTHONPATH_VAL) python3 -m hip_ball_density.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH_VAL) python3 -m hip_ball_density.cli serve --host 0.0.0.0 --port 8000
