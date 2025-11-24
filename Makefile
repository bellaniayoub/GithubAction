.PHONY: install format train eval

# Install dependencies
install:
	pip install --upgrade pip && \
	pip install -r requirements.txt

# Format code using black
format:
	black *.py

# Run training script
train:
	python train.py

# Generate CML report
eval:
	echo "## Model Metrics" > report.md
	cat ./Results/metrics.txt >> report.md
	echo '\n## Confusion Matrix Plot' >> report.md
	echo '![Confusion Matrix](./Results/model_results.png)' >> report.md
	cml comment create report.md
