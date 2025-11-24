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

# Update branch with new results
update-branch:
	git config --global user.name $(USER_NAME)
	git config --global user.email $(USER_EMAIL)
	git add Models/ Results/
	git commit -am "Update with new results"
	git push --force origin HEAD:update
