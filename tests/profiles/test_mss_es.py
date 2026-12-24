from unittest import mock

from iiif.profiles.mss import MSSElasticsearchHandler, rebuild_data

MOCK_HOST = 'http://not.a.real.es.host:9200'
MSS_INDEX = 'mss'


def make_es_response(*hits):
    hits_mock = mock.Mock()
    hits_mock.hits = [{'_source': hit} for hit in hits]
    hits_mock.total.value = len(hits)
    body_mock = mock.MagicMock()
    body_mock.body.__getitem__ = lambda _, x: (
        hits_mock if x == '_hits' else mock.MagicMock()
    )
    return body_mock


@mock.patch('elasticsearch.AsyncElasticsearch.search', new_callable=mock.AsyncMock)
async def test_get_mss_doc(mock_search):
    mock_doc = {'data': {'a': {'_u': 'doc', '_t': 'doc', '_k': 'doc'}}}
    mock_response = make_es_response(mock_doc)
    mock_search.return_value = mock_response
    handler = MSSElasticsearchHandler([MOCK_HOST], limit=1, mss_index=MSS_INDEX)
    try:
        total, doc = await handler.get_mss_doc('some-guid')
        assert total == 1
        assert doc == rebuild_data(mock_doc['data'])
    finally:
        await handler.close()


@mock.patch('elasticsearch.AsyncElasticsearch.search', new_callable=mock.AsyncMock)
async def test_get_mss_doc_none_found(mock_search):
    mock_response = make_es_response()
    mock_search.return_value = mock_response
    handler = MSSElasticsearchHandler([MOCK_HOST], limit=1, mss_index=MSS_INDEX)
    try:
        total, doc = await handler.get_mss_doc('some-guid')
        assert total == 0
        assert doc is None
    finally:
        await handler.close()


@mock.patch('elasticsearch.AsyncElasticsearch.search', new_callable=mock.AsyncMock)
async def test_get_mss_doc_many_found(mock_search):
    mock_docs = [
        {'data': {'a': {'_u': 'doc', '_t': 'doc', '_k': 'doc'}}},
        {'data': {'a': {'_u': 'doc', '_t': 'doc', '_k': 'doc'}}},
    ]
    mock_response = make_es_response(*mock_docs)
    mock_search.return_value = mock_response
    handler = MSSElasticsearchHandler([MOCK_HOST], limit=1, mss_index=MSS_INDEX)
    try:
        total, doc = await handler.get_mss_doc('some-guid')
        assert total == len(mock_docs)
        assert doc == rebuild_data(mock_docs[0]['data'])
    finally:
        await handler.close()
