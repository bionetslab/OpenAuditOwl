import json
import subprocess

import pymupdf
import pytest

from openauditowl.inputs import fingerprint, prepare_inputs


def make_pdf(path):
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((30, 30), "Table 1: reported accuracy 0.85")
        document.save(path)
    return path


def make_repo(path):
    path.mkdir(parents=True)
    (path / "main.py").write_text("print('train')\n")
    return path


def prepare(tmp_path, repositories, urls=()):
    pdf = make_pdf(tmp_path / "source.pdf")
    destination = tmp_path / "paper"
    prepare_inputs(pdf, destination, repositories, list(urls))
    return destination


def test_clean_prepare_writes_inputs_and_a_matching_fingerprint(tmp_path):
    repository = make_repo(tmp_path / "repo")
    paper = prepare(tmp_path, [repository])
    assert (paper / "paper.pdf").is_file()
    assert (paper / "paper_text.txt").read_text().strip()
    assert (paper / "code" / "repo" / "main.py").is_file()
    manifest = json.loads((paper / "input_manifest.json").read_text())
    assert manifest["repo_sources"] == [str(repository.resolve())]
    assert manifest["snapshot"] == fingerprint(paper)


def test_failed_prepare_leaves_no_destination_and_a_retry_works(tmp_path):
    destination = tmp_path / "paper"
    pdf = make_pdf(tmp_path / "source.pdf")
    with pytest.raises(FileNotFoundError):
        prepare_inputs(pdf, destination, [tmp_path / "missing"], [])
    assert not destination.exists()
    prepare_inputs(pdf, destination, [make_repo(tmp_path / "repo")], [])
    assert (destination / "input_manifest.json").is_file()


def test_clone_failure_removes_the_partial_destination(tmp_path):
    destination = tmp_path / "paper"
    with pytest.raises(subprocess.CalledProcessError):
        prepare_inputs(
            make_pdf(tmp_path / "source.pdf"),
            destination,
            [],
            [str(tmp_path / "missing-url-repo")],
        )
    assert not destination.exists()


def test_duplicate_local_repository_names_are_refused(tmp_path):
    first = make_repo(tmp_path / "a" / "repo")
    second = make_repo(tmp_path / "b" / "repo")
    destination = tmp_path / "paper"
    with pytest.raises(ValueError, match="Duplicate repository name: repo"):
        prepare_inputs(make_pdf(tmp_path / "source.pdf"), destination, [first, second], [])
    assert not destination.exists()


def test_local_and_url_repository_names_collide(tmp_path):
    repository = make_repo(tmp_path / "repo")
    destination = tmp_path / "paper"
    with pytest.raises(ValueError, match="Duplicate repository name: repo"):
        prepare_inputs(make_pdf(tmp_path / "source.pdf"), destination, [repository], ["https://example.com/repo.git"])
    assert not destination.exists()


def test_repository_named_git_is_refused(tmp_path):
    repository = make_repo(tmp_path / ".git")
    destination = tmp_path / "paper"
    with pytest.raises(ValueError):
        prepare_inputs(make_pdf(tmp_path / "source.pdf"), destination, [repository], [])
    assert not destination.exists()


def test_pdf_directory_is_refused(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.mkdir()
    destination = tmp_path / "paper"
    with pytest.raises(ValueError, match="PDF is not a file"):
        prepare_inputs(pdf, destination, [], [])
    assert not destination.exists()


def test_fingerprint_refuses_a_code_symlink_that_escapes_the_paper(tmp_path):
    paper = prepare(tmp_path, [make_repo(tmp_path / "repo")])
    assert fingerprint(paper)["sha256"]
    outside = tmp_path / "outside"
    (paper / "code").rename(outside)
    (paper / "code").symlink_to(outside)
    with pytest.raises(ValueError, match="Input symlink escapes paper folder: code"):
        fingerprint(paper)


def test_git_init_without_a_commit_is_accepted(tmp_path):
    repository = make_repo(tmp_path / "repo")
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    paper = prepare(tmp_path, [repository])
    manifest = json.loads((paper / "input_manifest.json").read_text())
    assert manifest["snapshot"]["git_revisions"] == {}


def test_output_inside_a_source_repository_is_refused(tmp_path):
    repository = make_repo(tmp_path / "repo")
    pdf = make_pdf(tmp_path / "source.pdf")
    destination = repository / "paper"
    with pytest.raises(ValueError, match="inside a source repository"):
        prepare_inputs(pdf, destination, [repository], [])
    assert not destination.exists()
