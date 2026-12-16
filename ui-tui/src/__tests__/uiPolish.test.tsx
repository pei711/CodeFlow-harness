// SPDX-License-Identifier: MIT
// Copyright (c) 2026 EverMind.
// See NOTICES.md.

import { Box, renderSync } from '@hermes/ink'
import { render } from 'ink-testing-library'
import React from 'react'
import { PassThrough } from 'stream'
import { describe, expect, it } from 'vitest'

import { contextMeter, StatusRule } from '../components/appChrome.js'
import { Panel, SessionPanel } from '../components/branding.js'
import { HelpHint } from '../components/helpHint.js'
import { formatRelativeAge } from '../components/sessionSidebar.js'
import { stripAnsi } from '../lib/text.js'
import { DEFAULT_THEME } from '../theme.js'

describe('contextMeter', () => {
  it('computes 5-cell progress bar and pressure tiers accurately', () => {
    expect(contextMeter(0)).toEqual({ bar: '░░░░░', tier: 'good' })
    expect(contextMeter(42)).toEqual({ bar: '██░░░', tier: 'good' })
    expect(contextMeter(65)).toEqual({ bar: '███░░', tier: 'warn' })
    expect(contextMeter(85)).toEqual({ bar: '████░', tier: 'bad' })
    expect(contextMeter(98)).toEqual({ bar: '█████', tier: 'critical' })
    expect(contextMeter(140)).toEqual({ bar: '█████', tier: 'critical' })
  })
})

describe('StatusRule', () => {
  it('renders context meter bar alongside model and cwd', () => {
    const { lastFrame } = render(
      <StatusRule
        bgCount={0}
        busy={false}
        cols={100}
        cwdLabel="~/CodeFlow"
        model="anthropic/claude-sonnet-4-6"
        status="ready"
        statusColor={DEFAULT_THEME.color.statusGood}
        t={DEFAULT_THEME}
        usage={{
          cache_read: 0,
          cache_write: 0,
          context_max: 100000,
          context_percent: 60,
          context_used: 60000,
          input: 1000,
          output: 200,
          total: 1200
        }}
      />
    )
    const frame = lastFrame() ?? ''

    expect(frame).toContain('sonnet 4.6')
    expect(frame).toContain('███░░ 60%')
    expect(frame).toContain('~/CodeFlow')
  })
})

describe('SessionPanel and Panel framing', () => {
  it('renders SessionPanel inside a rounded frame with quick-action hints', () => {
    const { lastFrame } = render(
      <SessionPanel
        info={{
          cwd: '/repo/codeflow',
          model: 'openai/gpt-5',
          provider: 'openai',
          skills: { coding: ['refactor'] },
          tools: { fs: ['read', 'write'] },
          version: '0.9.0'
        }}
        maxCols={96}
        sid="sess-42"
        t={DEFAULT_THEME}
      />
    )
    const frame = lastFrame() ?? ''

    expect(frame).toContain('╭')
    expect(frame).toContain('╰')
    expect(frame).toContain('/help commands')
    expect(frame).toContain('/resume sessions')
    expect(frame).toContain('/model switch')
    expect(frame).toContain('!cmd shell')
  })

  it('renders Panel with rounded border and title header', () => {
    const { lastFrame } = render(
      <Panel
        sections={[{ rows: [['/status', 'show runtime health']], title: 'Diagnostics' }]}
        t={DEFAULT_THEME}
        title="Runtime Help"
      />
    )
    const frame = lastFrame() ?? ''

    expect(frame).toContain('╭')
    expect(frame).toContain('Runtime Help')
    expect(frame).toContain('Diagnostics')
  })
})

describe('formatRelativeAge', () => {
  const now = 1_700_000_000_000

  it('formats sub-minute, minute, hour, yesterday, and multi-day ages', () => {
    expect(formatRelativeAge(now / 1000 - 20, now)).toBe('just now')
    expect(formatRelativeAge(now / 1000 - 300, now)).toBe('5m ago')
    expect(formatRelativeAge(now / 1000 - 7200, now)).toBe('2h ago')
    expect(formatRelativeAge(now / 1000 - 86400, now)).toBe('yesterday')
    expect(formatRelativeAge(now / 1000 - 86400 * 4, now)).toBe('4d ago')
  })
})

describe('HelpHint', () => {
  it('shows expanded quick commands including /model, /sessions, and !cmd', async () => {
    const stdout = new PassThrough()
    const stdin = new PassThrough()
    const stderr = new PassThrough()
    let output = ''

    Object.assign(stdout, { columns: 80, isTTY: true, rows: 24 })
    Object.assign(stdin, { isTTY: true, ref: () => {}, setRawMode: () => {}, unref: () => {} })
    Object.assign(stderr, { isTTY: true })
    stdout.on('data', chunk => {
      output += chunk.toString()
    })

    const instance = renderSync(
      <Box flexDirection="column" height={24} justifyContent="flex-end">
        <Box minHeight={1} position="relative">
          <HelpHint t={DEFAULT_THEME} />
        </Box>
      </Box>,
      {
        patchConsole: false,
        stderr: stderr as NodeJS.WriteStream,
        stdin: stdin as NodeJS.ReadStream,
        stdout: stdout as NodeJS.WriteStream
      }
    )

    await new Promise(resolve => setTimeout(resolve, 40))
    instance.unmount()
    instance.cleanup()
    const csiPattern = new RegExp(`${String.fromCharCode(27)}\\[[0-9;?]*[A-Za-z]`, 'g')
    const clean = stripAnsi(output).replace(csiPattern, ' ')

    expect(clean).toMatch(/quick\s*help/)
    expect(clean).toContain('/model')
    expect(clean).toContain('/sessions')
    expect(clean).toContain('!cmd')
  })
})
