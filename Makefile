.PHONY: install test figures serve clean
install:
	python -m pip install -e '.[all,tracing,figures,test]'
test:
	python -m pytest -q
figures:
	bash scripts/render_diagrams.sh
serve:
	esearch serve
clean:
	rm -rf build dist *.egg-info .pytest_cache
